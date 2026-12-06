# Data

The datasets are not redistributed. Download them from their original sources and place them as
shown below, or point the scripts to another folder with `CONTRASTIOT_DATA_DIR=/path/to/data`.

```text
data/
├── cicids2017/cleaned_improved_cicids2017.csv               CICIDS2017, cleaned version (16 classes) [1]
├── rtiot2022/RT_IOT2022.csv                                   RT-IoT2022 (UCI Machine Learning Repository)
└── wustl_ehms2020/wustl-ehms-2020_with_attacks_categories.csv WUSTL-EHMS-2020 with attack categories
```

[1] https://www.kaggle.com/datasets/ericanacletoribeiro/cicids2017-cleaned-and-preprocessed

Step 0 (`experiments/s0_data_audit.py`) reads each file, checks the preprocessing, and caches the
preprocessed splits in `cache/<dataset>/prepared.pkl`.
