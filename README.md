# U-Net-MEC
U-Net for MEC MXI data

The artificial features from the X-ray imaging system can be considered a feature layer. Traditional denoising methods and other deep-learning denoising models don’t work well in this case. To remove the feature layer, we train a U-Net to learn what it looks like. Because the XFEL central energy can drift slightly, the beam pointing and the imaging system focus may also change, causing the features to shift slightly from shot to shot. However, once the U-Net learns the feature layer, it can handle these small variations.

Some image-loading functions (i.e., psana) only work if you have access to S3DF at SLAC. Avoid using those functions if you don’t have access.

Our training works best with mode-normalized images because we trained the model only on the sample region. For accurate X-ray transmission measurements, we still use percentile normalization on the full output images.

You can find the results obtained using the model on our data in this paper: https://doi.org/10.1038/s41598-026-80553-7
