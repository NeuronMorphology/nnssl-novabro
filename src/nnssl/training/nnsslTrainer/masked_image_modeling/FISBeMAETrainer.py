"""nnssl MAE trainers for FISBe (Dataset601_FISBeCompletelyMAE, config `noresample`).

nnssl only searches its own package for trainers (nnssl/training/nnsslTrainer), so this file lives in the
fork NovaBro/nnssl-novabro (branch fisbe-mae). Used by neuroinfo_fruitfly sbatch/nnssl/nnssl_pretrain_sbatch.sh.

FISBeMAETrainer = stock BaseMAETrainer (nnssl ResEnc-L U-Net = the same architecture as our Dataset501
nnUNetResEncUNetLPlans; 160^3 patches; 75 % of 16^3 blocks zeroed; MSE on masked voxels; SGD lr 1e-2 + poly;
batch 2; 250 train / 50 val iterations per epoch) with checkpoint_latest every 10 epochs (stock: 20).
Subclasses only set the epoch count so that one run fits a single <= 5 h L40S job.
FISBeMAE3chTrainer* (2026-12-03 pilot): 3-channel input/output on Dataset604 (one image per case, channels stacked).
"""
import torch

from nnssl.training.loss.mse_loss import MAEMSELoss
from nnssl.training.nnsslTrainer.masked_image_modeling.BaseMAETrainer import BaseMAETrainer


class FISBeMAETrainer(BaseMAETrainer):
    def __init__(self, plan, configuration_name, fold, pretrain_json, device: torch.device = torch.device("cuda")):
        super().__init__(plan, configuration_name, fold, pretrain_json, device)
        self.save_every = 10


class FISBeMAETrainer_smoke(FISBeMAETrainer):
    """3 epochs: timing (epoch 1 includes torch.compile) + a checkpoint for the finetune smoke test."""

    def __init__(self, plan, configuration_name, fold, pretrain_json, device: torch.device = torch.device("cuda")):
        super().__init__(plan, configuration_name, fold, pretrain_json, device)
        self.num_epochs = 3
        self.save_every = 1


class FISBeMAETrainer_180ep(FISBeMAETrainer):
    """5 h budget. Smoke (L40S, 23977245): 75.7 s/epoch steady, epoch 1 228 s (compile), ~150 s staging/init.
    180 x 76 s + overhead ~= 3.9 h (4.1 h at 80 s/epoch). = 45k iterations x batch 2."""

    def __init__(self, plan, configuration_name, fold, pretrain_json, device: torch.device = torch.device("cuda")):
        super().__init__(plan, configuration_name, fold, pretrain_json, device)
        self.num_epochs = 180


class FISBeMAE20xTrainer(FISBeMAETrainer):
    """Dataset602 = FISBe completely train+val (0.44 um iso) + 500 himanshu_20x_2k volumes on their native grid
    (0.52 x 0.52 x 1.0 um, Z 93-177 slices), config noresample. Run with -num_gpus 4: total batch 8 = 2 per GPU
    (nnssl's BS8 recipe, lr 1e-2 unchanged). Patch (Z, Y, X) = (96, 192, 192) instead of 160^3 so 20x crops are
    not mostly zero padding (3.5 Mvox, 86 % of 160^3; divisible by 32 for the 5 strided stages and by 16 for the
    mask blocks)."""

    def __init__(self, plan, configuration_name, fold, pretrain_json, device: torch.device = torch.device("cuda")):
        super().__init__(plan, configuration_name, fold, pretrain_json, device)
        self.config_plan.patch_size = (96, 192, 192)
        self.total_batch_size = 8


class FISBeMAE20xTrainer_smoke(FISBeMAE20xTrainer):
    """3 epochs: DDP check + s/epoch for sizing the 5 h run."""

    def __init__(self, plan, configuration_name, fold, pretrain_json, device: torch.device = torch.device("cuda")):
        super().__init__(plan, configuration_name, fold, pretrain_json, device)
        self.num_epochs = 3
        self.save_every = 1


class FISBeMAE20xTrainer_160ep(FISBeMAE20xTrainer):
    """5 h budget without a separate DDP smoke test (user, 2026-11-24: avoid two whole-node queue waits).
    Estimate ~70 s/epoch (run 1: 75.7 s/epoch at 1 GPU, 160^3, batch 2; here 86 % of the voxels per GPU + DDP
    overhead); 160 epochs still fit 5 h at up to ~105 s/epoch. 160 x 250 x 8 = 320k crops."""

    def __init__(self, plan, configuration_name, fold, pretrain_json, device: torch.device = torch.device("cuda")):
        super().__init__(plan, configuration_name, fold, pretrain_json, device)
        self.num_epochs = 160


class FISBeMAE20xCurTrainer(FISBeMAETrainer):
    """Option 1 (2026-11-29): Dataset603 = FISBe completely train+val + the same 500 himanshu_20x_2k volumes as run 2,
    but curated: 12-bit re-decode from .h5j and resampled to 0.44 um isotropic (config `median`, spacing 0.44).
    Patch back to nnssl's 160^3 (20x stacks are now ~210-400 slices), total batch 8 over 4 GPUs as in run 2, and
    **50/50 crop sampling** between FISBe and 20x images (uniform image sampling gave FISBe only ~4 % of crops)."""

    FISBE_SUBSET = "fisbe_completely"
    FISBE_SHARE = 0.5

    def __init__(self, plan, configuration_name, fold, pretrain_json, device: torch.device = torch.device("cuda")):
        super().__init__(plan, configuration_name, fold, pretrain_json, device)
        self.total_batch_size = 8

    def get_plain_dataloaders(self, initial_patch_size):
        import numpy as np
        from nnssl.ssl_data.dataloading.data_loader_3d import nnsslDataLoader3D

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        ids = list(dataset_tr.image_identifiers)  # nnsslDataLoader3D samples from exactly this list, in this order
        is_f = np.array([dataset_tr.image_dataset[i].dataset_index == self.FISBE_SUBSET for i in ids])
        if not is_f.any() or is_f.all():
            raise RuntimeError(f"50/50 sampling needs both subsets; FISBe images: {int(is_f.sum())}/{len(ids)}")
        p = np.where(is_f, self.FISBE_SHARE / is_f.sum(), (1 - self.FISBE_SHARE) / (~is_f).sum())
        p = p / p.sum()
        self.print_to_log_file(f"crop sampling: {int(is_f.sum())} FISBe images share {self.FISBE_SHARE:.0%}, "
                               f"{int((~is_f).sum())} 20x images share {1 - self.FISBE_SHARE:.0%}")
        dl_tr = nnsslDataLoader3D(dataset_tr, self.batch_size, initial_patch_size, self.config_plan.patch_size,
                                  sampling_probabilities=p, pad_sides=None)
        dl_val = nnsslDataLoader3D(dataset_val, self.batch_size, self.config_plan.patch_size,
                                   self.config_plan.patch_size, sampling_probabilities=None, pad_sides=None)
        return dl_tr, dl_val


class FISBeMAE20xCurTrainer_160ep(FISBeMAE20xCurTrainer):
    """5 h budget, 4 L40S. Run 1: 75.7 s/epoch at 160^3 batch 2 on 1 GPU (= per-GPU load here); run 2 (4 GPUs,
    96x192x192): 71 s/epoch median. Expect ~80 s/epoch -> 160 epochs ~3.6 h + startup (compile now 8 threads + cache)."""

    def __init__(self, plan, configuration_name, fold, pretrain_json, device: torch.device = torch.device("cuda")):
        super().__init__(plan, configuration_name, fold, pretrain_json, device)
        self.num_epochs = 160


class MAEMSELossAllChannels(MAEMSELoss):
    """MAEMSELoss for C > 1 input channels. The MAE block mask is (B, 1, Z, Y, X) and is shared by all channels (the
    same blocks are hidden in every colour, so no channel can fill in another). Stock MAEMSELoss sums the error over
    the C channels but divides by the masked-voxel count of the 1-channel mask, i.e. a C x larger loss (~C x the lr
    under SGD). Expanding the mask to C makes it the mean over masked voxels x channels; identical for C = 1."""

    def forward(self, model_output: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return super().forward(model_output, target, mask.expand_as(target))


class FISBeMAE3chTrainer(FISBeMAETrainer):
    """3-channel pilot (2026-12-03): Dataset604_FISBeCompletelyMAE3ch = the same 23 FISBe completely train+val cases
    and split as Dataset601, but ONE image per case with the 3 MCFO channels stacked (3, Z, Y, X), so the MAE sees
    colour. Network input and reconstruction target are 3 channels (stem 3 -> 32, head 32 -> 3); everything else as
    FISBeMAETrainer (ResEnc-L, 160^3, 75 % of 16^3 blocks masked in all channels, SGD lr 1e-2, batch 2). The nnU-Net
    finetune loads the 3-channel stem directly (it repeats the stem only when the checkpoint has fewer channels)."""

    def __init__(self, plan, configuration_name, fold, pretrain_json, device: torch.device = torch.device("cuda")):
        super().__init__(plan, configuration_name, fold, pretrain_json, device)
        self.num_input_channels = 3
        self.num_output_channels = 3

    def build_loss(self):
        return MAEMSELossAllChannels()


class FISBeMAE3chTrainer_smoke(FISBeMAE3chTrainer):
    """3 epochs: s/epoch with 3x the bytes per crop (data loading may become the limit) + a checkpoint."""

    def __init__(self, plan, configuration_name, fold, pretrain_json, device: torch.device = torch.device("cuda")):
        super().__init__(plan, configuration_name, fold, pretrain_json, device)
        self.num_epochs = 3
        self.save_every = 1


class FISBeMAE3chTrainer_180ep(FISBeMAE3chTrainer):
    """Same schedule as MAE run 1 (FISBeMAETrainer_180ep: 180 x 250 iterations x batch 2, 1 L40S, <= 5 h)."""

    def __init__(self, plan, configuration_name, fold, pretrain_json, device: torch.device = torch.device("cuda")):
        super().__init__(plan, configuration_name, fold, pretrain_json, device)
        self.num_epochs = 180
