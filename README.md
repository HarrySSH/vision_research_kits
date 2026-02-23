# Vision_research_kit




vision_research_kit/
├── README.md
├── pyproject.toml
├── requirements.txt
├── configs/
│ ├── imagenet/
│ │ ├── resnext50_32x4d.yaml
│ │ └── vit_tiny.yaml
├── scripts/
│ ├── train.sh
│ └── eval.sh
├── src/
│ └── vrk/
│ ├── __init__.py
│ ├── registries.py
│ ├── utils/
│ │ ├── common.py
│ │ ├── mixup.py
│ │ ├── aug.py
│ │ ├── checkpoint.py
│ │ └── logging.py
│ ├── data/
│ │ ├── imagenet.py
│ │ └── transforms.py
│ ├── layers/
│ │ ├── conv_bn_act.py
│ │ ├── squeeze_excite.py
│ │ ├── mhsa.py
│ │ ├── droppath.py
│ │ └── positional.py
│ ├── blocks/
│ │ ├── resnext.py
│ │ └── transformer.py
│ ├── backbones/
│ │ ├── resnetx.py
│ │ └── vit.py
│ ├── heads/
│ │ └── classification.py
│ ├── model.py
│ ├── factory.py
│ └── train_loop.py
└── tests/
├── test_build.py
└── test_forward.py
