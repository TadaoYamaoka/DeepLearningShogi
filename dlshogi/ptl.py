import logging
import os
from collections import defaultdict
from functools import partial, update_wrapper
from types import MethodType

import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks.progress.tqdm_progress import Tqdm, TQDMProgressBar
from lightning.pytorch.cli import LightningCLI, instantiate_class
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn, update_bn
from torch.utils.data import DataLoader, Dataset, RandomSampler, get_worker_info
from torch.utils.data.distributed import DistributedSampler

from dlshogi import cppshogi, serializers
from dlshogi.common import FEATURES1_NUM, FEATURES2_NUM, MAX_MOVE_LABEL_NUM
from dlshogi.data_loader import DataLoader as HcpeDataLoader
from dlshogi.data_loader import Hcpe3DataLoader
from dlshogi.network.policy_value_network import policy_value_network, compile_model
from dlshogi.optim import build_optimizer


class HcpeDataset(Dataset):
    def __init__(self, files):
        logger = logging.getLogger("lightning.pytorch.core")
        logger.info("Loading HcpeDataset")
        self.hcpe = HcpeDataLoader.load_files(files, logger)
        logger.info("position num = {}".format(len(self.hcpe)))

    def __len__(self):
        return len(self.hcpe)

    def __getitems__(self, indexes):
        batch_size = len(indexes)
        hcpevec = self.hcpe[indexes]
        pin_memory = get_worker_info() is None

        features1 = torch.empty(
            (batch_size, FEATURES1_NUM, 9, 9),
            dtype=torch.float32,
            pin_memory=pin_memory,
        )
        features2 = torch.empty(
            (batch_size, FEATURES2_NUM, 9, 9),
            dtype=torch.float32,
            pin_memory=pin_memory,
        )
        move = torch.empty((batch_size), dtype=torch.int64, pin_memory=pin_memory)
        result = torch.empty(
            (batch_size, 1), dtype=torch.float32, pin_memory=pin_memory
        )
        value = torch.empty(
            (batch_size, 1), dtype=torch.float32, pin_memory=pin_memory
        )

        cppshogi.hcpe_decode_with_value(
            hcpevec,
            features1.numpy(),
            features2.numpy(),
            move.numpy(),
            result.numpy(),
            value.numpy(),
        )

        return features1, features2, move, result, value


class Hcpe3Dataset(Dataset):
    def __init__(
        self,
        files,
        use_average,
        use_evalfix,
        temperature,
        patch,
        cache,
        decode_threads=2,
    ):
        self.files = files
        self.use_average = use_average
        self.use_evalfix = use_evalfix
        self.temperature = temperature
        self.patch = patch
        self.cache = cache
        self.decode_threads = decode_threads
        self.loaded_pid = None
        self.loaded_worker_id = None
        self.load()

    def load(self):
        logger = logging.getLogger("lightning.pytorch.core")
        logger.info("Loading Hcpe3Dataset")
        self.len, actual_len = Hcpe3DataLoader.load_files(
            self.files,
            self.use_average,
            self.use_evalfix,
            self.temperature,
            self.patch,
            self.cache,
            logger,
        )
        self.loaded_pid = os.getpid()
        self.loaded_worker_id = None
        if self.use_average:
            logger.info("position num before preprocessing = {}".format(actual_len))
        logger.info("position num = {}".format(self.len))

    def ensure_loaded(self):
        if not self.cache:
            return

        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info else None
        pid = os.getpid()
        if self.loaded_pid != pid or self.loaded_worker_id != worker_id:
            cppshogi.hcpe3_load_cache(self.cache)
            self.loaded_pid = pid
            self.loaded_worker_id = worker_id

    def __len__(self):
        return self.len

    def __getitems__(self, indexes):
        batch_size = len(indexes)
        indexes = np.array(indexes, dtype=np.uint64)
        self.ensure_loaded()
        pin_memory = get_worker_info() is None

        features1 = torch.empty(
            (batch_size, FEATURES1_NUM, 9, 9),
            dtype=torch.float32,
            pin_memory=pin_memory,
        )
        features2 = torch.empty(
            (batch_size, FEATURES2_NUM, 9, 9),
            dtype=torch.float32,
            pin_memory=pin_memory,
        )
        probability = torch.empty(
            (batch_size, 9 * 9 * MAX_MOVE_LABEL_NUM),
            dtype=torch.float32,
            pin_memory=pin_memory,
        )
        result = torch.empty(
            (batch_size, 1), dtype=torch.float32, pin_memory=pin_memory
        )
        value = torch.empty(
            (batch_size, 1), dtype=torch.float32, pin_memory=pin_memory
        )

        cppshogi.hcpe3_decode_with_value(
            indexes,
            features1.numpy(),
            features2.numpy(),
            probability.numpy(),
            result.numpy(),
            value.numpy(),
            self.decode_threads,
        )

        return features1, features2, probability, result, value


def collate(data):
    # DataLoader calls Dataset.__getitems__(indices), which already returns
    # a fully batched tuple of tensors. Do not apply default_collate here.
    return data


# The samplers below yield the same order as their base classes, but keep the
# indices in a NumPy array so that the garbage collector does not have to
# traverse a huge list of Python integers.
def iter_indices(indices):
    for i in range(0, len(indices), 65536):
        yield from indices[i : i + 65536].tolist()


class ArrayRandomSampler(RandomSampler):
    """RandomSampler without replacement over the whole dataset."""

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
        yield from iter_indices(torch.randperm(len(self.data_source), generator=g).numpy())


class ArrayDistributedSampler(DistributedSampler):
    """Shuffled DistributedSampler."""

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        n = len(self.dataset)
        positions = np.arange(self.rank, self.total_size, self.num_replicas)
        positions %= n  # wrap around for padding
        indices = torch.randperm(n, generator=g).numpy()[positions]
        del positions
        yield from iter_indices(indices)


class DataModule(pl.LightningDataModule):
    def __init__(
        self,
        train_files,
        val_files,
        batch_size=1024,
        drop_last=True,
        val_batch_size=1024,
        use_average=False,
        use_evalfix=False,
        temperature=1.0,
        patch=None,
        cache=None,
        num_workers=None,
        prefetch_factor=None,
        persistent_workers=None,
        use_distributed_sampler=True,
    ):
        super().__init__()
        self.save_hyperparameters()
        if num_workers is not None and num_workers > 0:
            if not cache:
                raise ValueError("cache is required when num_workers > 0")
            if not os.path.isfile(cache):
                raise ValueError("cache file is required when num_workers > 0")
        elif prefetch_factor is not None or persistent_workers:
            raise ValueError(
                "prefetch_factor and persistent_workers require num_workers > 0"
            )

        if num_workers is not None and num_workers <= 0:
            if prefetch_factor is not None:
                raise ValueError("prefetch_factor requires num_workers > 0")
            if persistent_workers:
                raise ValueError("persistent_workers requires num_workers > 0")

    def setup(self, stage: str):
        # Assign train/val datasets for use in dataloaders
        if stage == "fit":
            self.train_dataset = Hcpe3Dataset(
                self.hparams.train_files,
                self.hparams.use_average,
                self.hparams.use_evalfix,
                self.hparams.temperature,
                self.hparams.get("patch"),
                self.hparams.get("cache"),
                1
                if self.hparams.get("num_workers") is not None
                and self.hparams.num_workers > 0
                else 2,
            )

        # Assign validation/test/predict dataset for use in dataloader(s)
        if stage in ("fit", "validate", "test", "predict"):
            self.val_dataset = HcpeDataset(self.hparams.val_files)

    def train_dataloader(self, distributed=True):
        kwargs = {}
        if (
            distributed
            and self.trainer is not None
            and self.trainer.world_size > 1
            and self.hparams.use_distributed_sampler
        ):
            kwargs["sampler"] = ArrayDistributedSampler(
                self.train_dataset,
                num_replicas=self.trainer.world_size,
                rank=self.trainer.global_rank,
                seed=int(os.getenv("PL_GLOBAL_SEED", 0)),
            )
        else:
            kwargs["sampler"] = ArrayRandomSampler(self.train_dataset)
        if self.hparams.get("num_workers") is not None:
            kwargs["num_workers"] = self.hparams.num_workers
            if self.hparams.num_workers > 0:
                kwargs["pin_memory"] = True
        if self.hparams.get("prefetch_factor") is not None:
            kwargs["prefetch_factor"] = self.hparams.prefetch_factor
        if self.hparams.get("persistent_workers") is not None:
            kwargs["persistent_workers"] = self.hparams.persistent_workers

        return DataLoader(
            self.train_dataset,
            batch_size=self.hparams.batch_size,
            drop_last=self.hparams.drop_last,
            collate_fn=collate,
            **kwargs,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset, batch_size=self.hparams.val_batch_size, collate_fn=collate
        )

    def test_dataloader(self):
        return DataLoader(
            self.val_dataset, batch_size=self.hparams.val_batch_size, collate_fn=collate
        )

    def predict_dataloader(self):
        return DataLoader(
            self.val_dataset, batch_size=self.hparams.val_batch_size, collate_fn=collate
        )


def cross_entropy_loss_with_soft_target(pred, soft_targets):
    return torch.sum(-soft_targets * F.log_softmax(pred, dim=1), 1)


cross_entropy_loss = torch.nn.CrossEntropyLoss(reduction="none")
bce_with_logits_loss = torch.nn.BCEWithLogitsLoss()


def accuracy(y, t):
    return (torch.max(y, 1)[1] == t).sum() / len(t)


def binary_accuracy(y, t):
    pred = y >= 0
    truth = t >= 0.5
    return pred.eq(truth).sum() / len(t)


class Model(pl.LightningModule):
    def __init__(
        self,
        network="resnet10_relu",
        val_lambda=0.333,
        val_lambda_decay_epoch=None,
        use_ema=False,
        update_bn=True,
        ema_start_epoch=1,
        ema_freq=250,
        ema_decay=0.9,
        lr_scheduler_interval="epoch",
        model_filename=None,
        resume_model=None,
        use_compile=False,
        compile_backend=None,
        compile_mode=None,
        compile_fullgraph=False,
        compile_dynamic=False,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = policy_value_network(network)
        if resume_model:
            checkpoint = torch.load(resume_model, map_location="cpu")
            self.model.load_state_dict(checkpoint["model"])
        if use_ema:
            self.ema_model = AveragedModel(
                self.model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay)
            )
            self.ema_model.requires_grad_(False)
        self._set_forward_model(self.model)
        self.validation_step_outputs = defaultdict(list)
        self.val_lambda = val_lambda

    def _compile_model(self, model):
        if not self.hparams.use_compile:
            return model
        return compile_model(
            model,
            backend=self.hparams.get("compile_backend"),
            mode=self.hparams.get("compile_mode"),
            fullgraph=self.hparams.compile_fullgraph,
            dynamic=self.hparams.compile_dynamic,
            logger=logging.getLogger("lightning.pytorch.core"),
        )

    def _set_forward_model(self, model):
        object.__setattr__(self, "_forward_model", self._compile_model(model))

    def forward(self, features1, features2):
        return self._forward_model(features1, features2)

    def on_train_epoch_start(self):
        # update val_lambda
        if self.hparams.val_lambda_decay_epoch:
            self.val_lambda = max(
                0,
                self.hparams.val_lambda * (1 - self.current_epoch / self.hparams.val_lambda_decay_epoch)
            )
            self.log("val_lambda", self.val_lambda)

    def training_step(self, batch, batch_idx):
        features1, features2, probability, result, value = batch
        y1, y2 = self(features1, features2)
        loss1 = cross_entropy_loss_with_soft_target(y1, probability).mean()
        loss2 = bce_with_logits_loss(y2, result)
        loss3 = bce_with_logits_loss(y2, value)
        loss = (
            loss1
            + (1 - self.val_lambda) * loss2
            + self.val_lambda * loss3
        )
        self.log("train/loss", loss)
        self.log("train/policy_loss", loss1)
        self.log("train/result_loss", loss2)
        self.log("train/value_loss", loss3)
        return loss

    def _has_ema_updates(self):
        return self.hparams.use_ema and self.ema_model.n_averaged.item() > 0

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if (
            self.hparams.use_ema
            and self.current_epoch >= self.hparams.ema_start_epoch
            and self.global_step % self.hparams.ema_freq == 0
        ):
            self.ema_model.update_parameters(self.model)

    def on_train_epoch_end(self):
        if (
            self._has_ema_updates()
            and self.hparams.update_bn
            and self.current_epoch == self.trainer.max_epochs - 1
            and self.current_epoch >= self.hparams.ema_start_epoch
        ):

            def data_loader():
                for x1, x2, _, _, _ in Tqdm(
                    self.trainer.datamodule.train_dataloader(distributed=False),
                    desc="update_bn",
                    dynamic_ncols=True,
                    bar_format=TQDMProgressBar.BAR_FORMAT,
                ):
                    yield {"x1": x1.to(self.device), "x2": x2.to(self.device)}

            forward_ = self.ema_model.forward
            self.ema_model.forward = lambda x: forward_(**x)
            with self.trainer.precision_plugin.train_step_context():
                update_bn(data_loader(), self.ema_model)
            del self.ema_model.forward

    def on_fit_end(self):
        if self.hparams.model_filename:
            model = self.ema_model.module if self._has_ema_updates() else self.model
            model_filename = self.hparams.model_filename.format(
                epoch=self.current_epoch, step=self.global_step
            )
            serializers.save_npz(
                os.path.join(self.trainer.log_dir, model_filename),
                model,
            )

    def validation_step(self, batch, batch_idx):
        features1, features2, move, result, value = batch
        y1, y2 = self(features1, features2)
        loss1 = cross_entropy_loss(y1, move).mean()
        loss2 = bce_with_logits_loss(y2, result)
        loss3 = bce_with_logits_loss(y2, value)
        loss = (
            loss1
            + (1 - self.hparams.val_lambda) * loss2
            + self.hparams.val_lambda * loss3
        )
        self.validation_step_outputs["val/loss"].append(loss)
        self.validation_step_outputs["val/policy_loss"].append(loss1)
        self.validation_step_outputs["val/result_loss"].append(loss2)
        self.validation_step_outputs["val/value_loss"].append(loss3)

        self.validation_step_outputs["val/policy_accuracy"].append(accuracy(y1, move))
        self.validation_step_outputs["val/value_accuracy"].append(
            binary_accuracy(y2, result)
        )

        entropy1 = (-F.softmax(y1, dim=1) * F.log_softmax(y1, dim=1)).sum(dim=1)
        self.validation_step_outputs["val/policy_entropy"].append(entropy1.mean())

        p2 = y2.sigmoid()
        # entropy2 = -(p2 * F.log(p2) + (1 - p2) * F.log(1 - p2))
        log1p_ey2 = F.softplus(y2)
        entropy2 = -(p2 * (y2 - log1p_ey2) + (1 - p2) * -log1p_ey2)
        self.validation_step_outputs["val/value_entropy"].append(entropy2.mean())

    def on_validation_epoch_end(self):
        for key, val in self.validation_step_outputs.items():
            self.log(key, torch.stack(val).mean(), sync_dist=True)
            val.clear()

    def on_test_start(self):
        if self._has_ema_updates():
            self._set_forward_model(self.ema_model)
        return super().on_test_start()

    def test_step(self, batch, batch_idx):
        self.validation_step(batch, batch_idx)

    def on_test_epoch_end(self):
        for key, val in self.validation_step_outputs.items():
            key = "test" + key[3:]
            self.log(key, torch.stack(val).mean(), sync_dist=True)
            val.clear()

    def on_test_end(self):
        super().on_test_end()
        if self._has_ema_updates():
            self._set_forward_model(self.model)


def _has_trainable_no_decay(model):
    hook = getattr(model, "no_weight_decay", None)
    if hook is None:
        return False
    names = set(hook())
    return any(p.requires_grad for n, p in model.named_parameters() if n in names)


class CustomLightningCLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        super().add_arguments_to_parser(parser)
        parser.link_arguments(
            "trainer.use_distributed_sampler", "data.use_distributed_sampler"
        )
        parser.add_argument("--param_optimizers", type=dict, default={},
                            help="{tag: optimizer config (class_path/init_args)}; "
                                 "optimizes model.<tag>_parameters() with that optimizer")

    def _add_configure_optimizers_method_to_model(self, subcommand):
        optimizer_init = self._get(self.config_init, "optimizer")
        routes = self._get(self.config_init, "param_optimizers") or {}
        network = self.model.model
        if not (self.auto_configure_optimizers and optimizer_init):
            if routes:
                raise ValueError("param_optimizers requires an automatically configured optimizer")
            return super()._add_configure_optimizers_method_to_model(subcommand)

        if not routes and not _has_trainable_no_decay(network):
            # Preserve Lightning's original parameter list, including frozen/EMA parameters.
            return super()._add_configure_optimizers_method_to_model(subcommand)

        # Construct optimizer and scheduler in Lightning's order so the scheduler
        # sees every param group, including those of routed optimizers.
        optimizer = build_optimizer(
            network, lambda init, params: instantiate_class(params, init), optimizer_init, routes
        )
        scheduler_init = self._get(self.config_init, "lr_scheduler")
        lr_scheduler = instantiate_class(optimizer, scheduler_init) if scheduler_init else None
        fn = partial(self.configure_optimizers, optimizer=optimizer, lr_scheduler=lr_scheduler)
        update_wrapper(fn, self.configure_optimizers)
        self.model.configure_optimizers = MethodType(fn, self.model)

    @staticmethod
    def configure_optimizers(lightning_module, optimizer, lr_scheduler=None):
        config = LightningCLI.configure_optimizers(lightning_module, optimizer, lr_scheduler)
        if lr_scheduler is not None and lightning_module.hparams.lr_scheduler_interval != "epoch":
            if not isinstance(config, dict):
                config = {"optimizer": optimizer, "lr_scheduler": {"scheduler": lr_scheduler}}
            config["lr_scheduler"]["interval"] = "step"
        return config


def main():
    CustomLightningCLI(Model, DataModule)


if __name__ == "__main__":
    main()
