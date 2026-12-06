import os
from detectron2.config import LazyCall as L
from detectron2.data.build import trivial_batch_collator
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torchvision import transforms

from spag_dit.data.bucket_sampler import SizeBatchSampler
from spag_dit.data.dataset import BaseDataset
from spag_dit.data.json_loader import load_json_anno
from spag_dit.data.sample_builder import SpaGDiTInferSampleBuilder, SpaGDiTTrainSampleBuilder
from spag_dit.data.utils import joint_filter, merge_annos
from spag_dit.evaluators import ImageVisualizer

image_size = 512
train_file_path = os.environ.get("SPAG_TRAIN_MANIFEST", "./samples/train/multilingual/manifest.json")
test_file_path = os.environ.get("SPAG_TEST_MANIFEST", "./test_set/manifest.json")

dataloader = OmegaConf.create()

train_dataset = L(BaseDataset)(
    dataset_anno=L(merge_annos)(
        annos=[
            L(load_json_anno)(
                anno_path=train_file_path,
                filter_func=L(joint_filter)(filters=[]),
            ),
        ]
    ),
    sample_builder=L(SpaGDiTTrainSampleBuilder)(
        image_transforms=L(transforms.Compose)(
            transforms=[
                L(transforms.ToTensor)(),
                L(transforms.Normalize)(mean=[0.5], std=[0.5]),
            ]
        ),
        random_choose_prompt=True,
        empty_prompts_prob=0.0,
        oss_load=False,
        text_position=True,
        text_position_drop_prob=0.2,
        position_type="text",
        target_size=image_size,
        cache=[],
    ),
)

batch_sampler = L(SizeBatchSampler)(
    dataset=train_dataset,
    batch_size=2,
    drop_last=True,
    resolution=image_size,
    shuffle=True,
)

dataloader.train = L(DataLoader)(
    dataset=train_dataset,
    batch_sampler=batch_sampler,
    pin_memory=True,
    collate_fn=trivial_batch_collator,
    num_workers=10,
)

dataloader.test = L(DataLoader)(
    dataset=L(BaseDataset)(
        dataset_anno=L(load_json_anno)(
            anno_path=test_file_path,
            filter_func=L(joint_filter)(filters=[]),
        ),
        sample_builder=L(SpaGDiTInferSampleBuilder)(
            image_transforms=L(transforms.Compose)(transforms=[]),
            text_position=False,
            oss_load=False,
        ),
    ),
    batch_size=1,
    collate_fn=trivial_batch_collator,
    drop_last=False,
    num_workers=0,
    shuffle=False,
)

dataloader.evaluator = L(ImageVisualizer)(
    html_path="${train.output_dir}/vis.html",
    image_save_dir="${train.output_dir}/images",
    prompt_as_vis_name=True,
    keep_previous_vis=3,
)
