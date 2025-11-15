## Installation

```bash
  cd /d E:\PhaHienBienSoXe
  pip install -r ./requirement.txt
  python app-gui.py


conda list --export > environment_conda_full.txt # Danh sách đầy đủ của Conda
pip freeze > requirements_pip_from_conda.txt   # Danh sách các gói mà pip thấy

## Vietnamese Plate Dataset

Dataset for train
(https://github.com/winter2897/Real-time-Auto-License-Plate-Recognition-with-Jetson-Nano/blob/main/doc/dataset.md) for sharing a part in this dataset.
# Dataset cho biển số

https://drive.google.com/file/d/1xchPXf7a1r466ngow_W_9bittRqQEf_T/view
# Dataset cho orc

https://drive.google.com/file/d/1bPux9J0e1mz-_Jssx4XX1-wPGamaS8mI/view
# Slide thuyết trình 

file:///E:/PhaHienBienSoXe/ThuyetTrinh.html
## Training

**Training code for Yolov5:**

Use code in ./training folder
```bash
  training/Plate_detection.ipynb     #for LP_Detection
  training/Letter_detection.ipynb    #for Letter_detection
```