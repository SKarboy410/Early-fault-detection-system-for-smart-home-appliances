This is the project I made for my deep learning course. This project is a DL-based anomaly/fault detection system for identifying potential refrigerator
malfunctions using multimodal sensor data.

This project uses the fridge measurements from the SMART-PDM dataset(Dataset source: https://zenodo.org/records/7245198). The proposed system analyses the three measurements which the SMART-PDM dataset provides: active power, current, and vibration. 

PyTorch is the library used for the deep learning. The model used here is an autoencoder, which is trained on normal operating data to learn the characteristic patterns
of a properly functioning refrigerator. For the actual fault detection, during testing, the models reconstructs the incoming data and calculates the reconstruction error and if this error is above a threshold, derived from normal operation data, then the observation is flagged as a potential malfunction.

Some other things about this project is the distribution of the normal and malfunction samples. The complete dataset consists of 1,111 observations, which were
divided into training and testing subsets using an 80:20 split.
The resulting distribution:
Dataset   Total   Normal   Malfunction
Training  888      869         19
Testing   223      218         5
Total     1,111    1,087       24

So as you can see the amount of malfunctions are very small, which made training a bit tricky. 

One last thing is the data preparation, in the notebooks folder, the dataset went through a StandardScaler to make all the units similar because many were all out of place. There are 92 features in this project, initially there were over a 100, but in the processing part the redundant ones were removed.

So that is this project, it was pretty fun to. In the future I'll delve into more ML and DL projects with respect to embedded system and robotics.

