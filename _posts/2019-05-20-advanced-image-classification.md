---
title: Advanced image classification - In Class Kaggle challenge
layout: post
date: 2019-05-20 10:00
image: "/assets/images/dslogo.png"
headerImage: true
tag:
- deep learning
- neural networks
- machine learning
- tensorflow
star: true
category: blog
author: alexolar
description: Andvanced image classification, and In Class Kaggle challenge for my university course. My solution presented.
---


# Advanced image classification techniques


```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from keras import backend
from keras_applications.resnext import preprocess_input

import keras_applications
import keras
```


Keras is already supporting pre-trained algorithms, however, since the Tensorflow 2.0 API builds on top of Keras its developement is happening differently as before. The applications are moved to `keras_application` a new GitHub [repository](https://github.com/keras-team/keras-applications) that is injected into the main package. It is the way in 2019 to migrate from the monilit structure to microservices and that is what being done for Keras.


```python
def random_crop(img, random_crop_size):
    assert img.shape[2] == 3
    height, width = img.shape[0], img.shape[1]
    dy, dx = random_crop_size
    x = np.random.randint(0, width - dx + 1)
    y = np.random.randint(0, height - dy + 1)
    return img[y:(y+dy), x:(x+dx), :]


def crop_generator(batches, crop_length):
    while True:
        batch_x, batch_y = next(batches)
        batch_crops = np.zeros((batch_x.shape[0], crop_length, crop_length, 3))
        for i in range(batch_x.shape[0]):
            batch_crops[i] = random_crop(batch_x[i], (crop_length, crop_length))
        yield (batch_crops, batch_y)
```

Random cropping is not part of Keras' `ImageDataGenerator` therefore I needed to implement one and I have found a great [article](https://jkjung-avt.github.io/keras-image-cropping/) about it on Google. After this I moved on to image color and perspective augmentation which is not as thoroughly implementead as in the `imgaug` package. I applied some image blur and perspective transform and also sharpening.


```python
import imgaug as ia
from imgaug import augmenters as iaa

seq = iaa.Sequential([
    iaa.Sometimes(0.65,
        iaa.GaussianBlur(sigma=(0, 0.1))
    ),
    iaa.Sometimes(0.75, iaa.Sharpen()),
    iaa.PerspectiveTransform(scale=0.09)
], random_order=True)

def color_generator(batches, seq):
    while True:
        batch_x, batch_y = next(batches)
        _batch_x = seq.augment_images(batch_x)
        yield (_batch_x, batch_y)
```


```python
from tensorflow.keras.preprocessing.image import ImageDataGenerator 
```


```python
def preprocess_input(x):
    x /= 255.
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    x[..., 0] -= mean[0]
    x[..., 1] -= mean[1]
    x[..., 2] -= mean[2]
    if std is not None:
        x[..., 0] /= std[0]
        x[..., 1] /= std[1]
        x[..., 2] /= std[2]

    return x/2.
```

Preprocessing is done as the imagenet standard, I used this because I needed to scale down the values after image augmentation by 2.


```python
train_datagen = ImageDataGenerator(
        shear_range = 0.25,
        zoom_range = 0.1,
        validation_split = 0.075,
        rotation_range = 10,
        horizontal_flip = True, 
        height_shift_range= 0.075,
        width_shift_range = 0.075,
        preprocessing_function=preprocess_input,
        data_format="channels_last"
        )

test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input, data_format="channels_last")

train_generator = train_datagen.flow_from_directory(
        '../input/data/train',
        target_size=(250, 250),
        batch_size=64,
        class_mode='categorical',
        subset="training")

train_generator = crop_generator(train_generator, 224)
train_generator = color_generator(train_generator, seq)

valid_generator = train_datagen.flow_from_directory(
        '../input/data/train',
        batch_size=32,
        target_size=(224, 224),
        class_mode='categorical',
        subset="validation")

test_generator = test_datagen.flow_from_directory(
        '../input/data/',
        target_size=(224, 224),
        shuffle=False,
        classes=['test'],
        batch_size=200)
```

    Found 3700 images belonging to 10 classes.
    Found 300 images belonging to 10 classes.
    Found 20000 images belonging to 1 classes.


It is very straighforward to load images from directories `data/train`, `data/test`, `data/validation` or just a split.

A cyclic learning rate is very good for speeding up the learning process, I found the implementation in [this](https://github.com/bckenstler/CLR) GitHub repository and they also have an accompanying article about it. *The implementation was left out intentionally since it is very long and the details can be found under the link.*


```python
clr = CyclicLR(base_lr=0.00001, max_lr=0.0001,
                        step_size=200., mode='exp_range',
                        gamma=0.96)
```


```python
from keras.applications.resnet50 import ResNet50
from keras.applications.resnet50 import decode_predictions
from keras.models import Sequential, Model, Input, load_model
from keras.layers import Dense, BatchNormalization, Dropout, GlobalAveragePooling2D, GlobalMaxPooling2D, Concatenate, Flatten
from keras.layers import Input
from keras.optimizers import Nadam

from keras.callbacks import EarlyStopping, ModelCheckpoint

n_adam = Nadam(lr=1e-5, epsilon=1e-7)

earlyStopping = EarlyStopping(monitor='val_acc', patience=10, verbose=1, mode='min')
mcp_save = ModelCheckpoint('best_model.hdf5', save_best_only=True, monitor='val_loss', mode='min')
```

```python
rnx101 = keras_applications.resnext.ResNeXt101(
        input_shape = (224, 224, 3), include_top = False, weights = 'imagenet', 
        backend = keras.backend, layers = keras.layers, models = keras.models,
        utils = keras.utils, classes=10)

len(rnx101.layers)
```

    Downloading data from https://github.com/keras-team/keras-applications/releases/download/resnet/resnext101_weights_tf_dim_ordering_tf_kernels_notop.h5
    169975808/169972280 [==============================] - 4s 0us/step

    477




```python
model = Sequential()

max_layers = 400

for layer in rnx101.layers[:max_layers]:
    layer.trainable = False
for layer in rnx101.layers[max_layers:]:
    layer.trainable = True
    
inputs = Input((224, 224, 3))
x = rnx101(inputs)
out1 = GlobalMaxPooling2D()(x)
out2 = GlobalAveragePooling2D()(x)
out3 = Flatten()(x)
out = Concatenate(axis=-1)([out1, out2, out3])
out = Dropout(0.1)(out)
out = Dense(64, activation='relu')(out)
out = Dropout(0.1)(out)
out = Dense(128, activation='relu')(out)
out = Dropout(0.1)(out)
out = Dense(32, activation='relu')(out)
out = Dense(10, activation='softmax')(out)
model = Model(inputs, out)
```

```python
model.compile(loss="categorical_crossentropy", optimizer=n_adam, metrics=["acc"])
model.summary()
```

    __________________________________________________________________________________________________
    Layer (type)                    Output Shape         Param #     Connected to                     
    ==================================================================================================
    input_2 (InputLayer)            (None, 224, 224, 3)  0                                            
    __________________________________________________________________________________________________
    resnext101 (Model)              (None, 7, 7, 2048)   42266560    input_2[0][0]                    
    __________________________________________________________________________________________________
    global_max_pooling2d_1 (GlobalM (None, 2048)         0           resnext101[1][0]                 
    __________________________________________________________________________________________________
    global_average_pooling2d_1 (Glo (None, 2048)         0           resnext101[1][0]                 
    __________________________________________________________________________________________________
    flatten_1 (Flatten)             (None, 100352)       0           resnext101[1][0]                 
    __________________________________________________________________________________________________
    concatenate_1 (Concatenate)     (None, 104448)       0           global_max_pooling2d_1[0][0]     
                                                                     global_average_pooling2d_1[0][0] 
                                                                     flatten_1[0][0]                  
    __________________________________________________________________________________________________
    dropout_1 (Dropout)             (None, 104448)       0           concatenate_1[0][0]              
    __________________________________________________________________________________________________
    dense_1 (Dense)                 (None, 64)           6684736     dropout_1[0][0]                  
    __________________________________________________________________________________________________
    dropout_2 (Dropout)             (None, 64)           0           dense_1[0][0]                    
    __________________________________________________________________________________________________
    dense_2 (Dense)                 (None, 128)          8320        dropout_2[0][0]                  
    __________________________________________________________________________________________________
    dropout_3 (Dropout)             (None, 128)          0           dense_2[0][0]                    
    __________________________________________________________________________________________________
    dense_3 (Dense)                 (None, 32)           4128        dropout_3[0][0]                  
    __________________________________________________________________________________________________
    dense_4 (Dense)                 (None, 10)           330         dense_3[0][0]                    
    ==================================================================================================
    Total params: 48,964,074
    Trainable params: 24,021,546
    Non-trainable params: 24,942,528
    __________________________________________________________________________________________________



```python
history = model.fit_generator(train_generator,
                    epochs=30,
                    steps_per_epoch=500,
                    validation_data=valid_generator,
                    validation_steps=125,
                    callbacks=[earlyStopping, mcp_save, clr])
```
    Epoch 1/30
    500/500 [==============================] - 966s 2s/step - loss: 0.5178 - acc: 0.8422 - val_loss: 0.1151 - val_acc: 0.9715
    ...
    Epoch 12/30
    500/500 [==============================] - 942s 2s/step - loss: 0.0050 - acc: 0.9988 - val_loss: 0.1873 - val_acc: 0.9695
    Epoch 13/30
    500/500 [==============================] - 947s 2s/step - loss: 0.0041 - acc: 0.9987 - val_loss: 0.1965 - val_acc: 0.9660
    Epoch 14/30
    500/500 [==============================] - 940s 2s/step - loss: 0.0048 - acc: 0.9987 - val_loss: 0.2110 - val_acc: 0.9647
    Epoch 15/30
    500/500 [==============================] - 948s 2s/step - loss: 0.0048 - acc: 0.9991 - val_loss: 0.1781 - val_acc: 0.9673
    Epoch 16/30
    357/500 [====================>.........] - ETA: 4:11 - loss: 0.0040 - acc: 0.9987


```python
# "Accuracy"
plt.plot(history.history['acc'])
plt.plot(history.history['val_acc'])
plt.title('Model accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['train', 'validation'], loc='upper left')
plt.show()
```

![png](/assets/images/20190520/output_18_1.png)


I loaded the ResNext model, freezed most of its layers, added a densely conneted layer at the bottom and trained it on my images with and early stopping callback and a best model saver callback. Accuracy goes up fast on the training set, this is due to the pre-initialized imagenet weights but validation accurary doesn't change much. The model itself is very good in the beginning as well.


```python
best_model = load_model('./best_model.hdf5')
best_model.compile(loss="categorical_crossentropy", optimizer=adam, metrics=["acc"])
best_model.summary()
```

    __________________________________________________________________________________________________
    Layer (type)                    Output Shape         Param #     Connected to                     
    ==================================================================================================
    input_2 (InputLayer)            (None, 224, 224, 3)  0                                            
    __________________________________________________________________________________________________
    resnext101 (Model)              (None, 7, 7, 2048)   42266560    input_2[0][0]                    
    __________________________________________________________________________________________________
    global_max_pooling2d_1 (GlobalM (None, 2048)         0           resnext101[1][0]                 
    __________________________________________________________________________________________________
    global_average_pooling2d_1 (Glo (None, 2048)         0           resnext101[1][0]                 
    __________________________________________________________________________________________________
    flatten_1 (Flatten)             (None, 100352)       0           resnext101[1][0]                 
    __________________________________________________________________________________________________
    concatenate_1 (Concatenate)     (None, 104448)       0           global_max_pooling2d_1[0][0]     
                                                                     global_average_pooling2d_1[0][0] 
                                                                     flatten_1[0][0]                  
    __________________________________________________________________________________________________
    dropout_1 (Dropout)             (None, 104448)       0           concatenate_1[0][0]              
    __________________________________________________________________________________________________
    dense_1 (Dense)                 (None, 64)           6684736     dropout_1[0][0]                  
    __________________________________________________________________________________________________
    dropout_2 (Dropout)             (None, 64)           0           dense_1[0][0]                    
    __________________________________________________________________________________________________
    dense_2 (Dense)                 (None, 128)          8320        dropout_2[0][0]                  
    __________________________________________________________________________________________________
    dropout_3 (Dropout)             (None, 128)          0           dense_2[0][0]                    
    __________________________________________________________________________________________________
    dense_3 (Dense)                 (None, 32)           4128        dropout_3[0][0]                  
    __________________________________________________________________________________________________
    dense_4 (Dense)                 (None, 10)           330         dense_3[0][0]                    
    ==================================================================================================
    Total params: 48,964,074
    Trainable params: 24,021,546
    Non-trainable params: 24,942,528
    __________________________________________________________________________________________________



```python
best_model.evaluate_generator(valid_generator, steps=50, verbose=1)
```

    50/50 [==============================] - 28s 568ms/step





    [0.10800429859012366, 0.9713333333333334]



Here I loaded an evaluated the best model. It achives 97% accuracy on the validation set that is augmented and cropped. Moving on, I predicted the test set and created a mapping for it.


```python
filenames = test_generator.filenames
nb_samples = len(filenames)

predictions = best_model.predict_generator(test_generator, steps=nb_samples//200, verbose=1)
predictions.shape
```

    100/100 [==============================] - 276s 3s/step





    (20000, 10)




```python
print(valid_generator.class_indices)

inv_map = {v: k for k, v in valid_generator.class_indices.items()}

submission = pd.DataFrame(data= {'ID': test_generator.filenames , 'sport' : np.argmax(predictions, axis=1)} )
submission = submission.replace(inv_map)

submission.head(n=10)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>ID</th>
      <th>sport</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>test/1000002.jpg</td>
      <td>waterpolo</td>
    </tr>
    <tr>
      <th>1</th>
      <td>test/1000417.jpg</td>
      <td>skiing</td>
    </tr>
    <tr>
      <th>2</th>
      <td>test/1001734.jpg</td>
      <td>table_tennis</td>
    </tr>
    <tr>
      <th>3</th>
      <td>test/1001837.jpg</td>
      <td>basketball</td>
    </tr>
    <tr>
      <th>4</th>
      <td>test/1002845.jpg</td>
      <td>table_tennis</td>
    </tr>
    <tr>
      <th>5</th>
      <td>test/1002915.jpg</td>
      <td>skiing</td>
    </tr>
    <tr>
      <th>6</th>
      <td>test/1004138.jpg</td>
      <td>skiing</td>
    </tr>
    <tr>
      <th>7</th>
      <td>test/1004719.jpg</td>
      <td>skiing</td>
    </tr>
    <tr>
      <th>8</th>
      <td>test/1004798.jpg</td>
      <td>waterpolo</td>
    </tr>
    <tr>
      <th>9</th>
      <td>test/1004986.jpg</td>
      <td>ice_hockey</td>
    </tr>
  </tbody>
</table>
</div>

However, with all this, i just achieved around 97% accuracy and I wanted to do more. I trained a ResNext50 model as well with the same preprocessing and architecture as it was above. After that I stacked the best models from the ResNext101 and the ResNext50 in 2/3, 1/3 proportion and implemented test time augmentation (TTA). I kept this very basic to not mess up the input test images by a lot because I wanted them to be predicted properly. With this I achived ~98% public score and ~97.7% private score. My algorithm generalized well, I was second on the public leaderboard and lost by 0.1% but won the private leaderbord by ~0.1%.

The code below presents the technique I used for my final submission:

```python
train_datagen = ImageDataGenerator(
        shear_range = 0.2,
        zoom_range = 0.15,
        validation_split = 0.5,
        rotation_range = 8,
        horizontal_flip = True, 
        height_shift_range= 0.05,
        width_shift_range = 0.05,
        preprocessing_function=preprocess_input,
        data_format="channels_last"
        )

# Very light augmentation for TTA
test_datagen = ImageDataGenerator(
        horizontal_flip = True, 
        height_shift_range= 0.05,
        width_shift_range = 0.05,
        shear_range = 0.2,
        zoom_range = 0.15,
        rotation_range = 8,
        preprocessing_function=preprocess_input,
        data_format="channels_last")

valid_generator = train_datagen.flow_from_directory(
        '../input/sportify-physdl/data/train',
        batch_size=32,
        target_size=(224, 224),
        class_mode='categorical',
        subset="validation")

test_generator = test_datagen.flow_from_directory(
        '../input/sportify-physdl/data/',
        target_size=(224, 224),
        shuffle=False,
        classes=['test'],
        batch_size=200)
```

    Found 2000 images belonging to 10 classes.
    Found 20000 images belonging to 1 classes.


```python
from keras.models import load_model
n_adam = Nadam()
```

Evaluation scores are better since half of the training data is used and most of it was used for training as well.

```python
model50 = load_model('../input/resnext50-from-keras-applications/best_model.hdf5')
model50.compile(loss="categorical_crossentropy", optimizer=n_adam, metrics=["acc"])
```
Preloading the ResNext50 model and evaluating it:

```python
model50.evaluate_generator(valid_generator, steps=50, verbose=1)
```

    50/50 [==============================] - 24s 472ms/step


    [0.02711409723153338, 0.991875]


```python
model101 = load_model('../input/resnext101-from-keras-applications/best_model.hdf5')
model101.compile(loss="categorical_crossentropy", optimizer=n_adam, metrics=["acc"])
```

Preloading the ResNext101 model and evaluating it:

```python
model101.evaluate_generator(valid_generator, steps=50, verbose=1)
```

    50/50 [==============================] - 29s 580ms/step

    [0.028136091275349957, 0.9924242424242424]


```python
filenames = test_generator.filenames
nb_samples = len(filenames)
tta_steps = 9
predictions = []
models = [model101, model50, model101] 

for model in models:
    for tta in range(tta_steps):
        predictions.append(model.predict_generator(test_generator, steps=nb_samples//200, verbose=1))
        test_generator.reset()

pred = np.argmax(np.mean(predictions, axis=0), axis=-1)
```

    100/100 [==============================] - 307s 3s/step
    100/100 [==============================] - 290s 3s/step
    ...
    100/100 [==============================] - 292s 3s/step
    100/100 [==============================] - 290s 3s/step



```python
inv_map = {v: k for k, v in valid_generator.class_indices.items()}

submission = pd.DataFrame(data= {'ID': test_generator.filenames , 'sport' : pred} )
submission = submission.replace(inv_map)

submission.head(n=10)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>ID</th>
      <th>sport</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>test/1000002.jpg</td>
      <td>waterpolo</td>
    </tr>
    <tr>
      <th>1</th>
      <td>test/1000417.jpg</td>
      <td>running</td>
    </tr>
    <tr>
      <th>2</th>
      <td>test/1001734.jpg</td>
      <td>waterpolo</td>
    </tr>
    <tr>
      <th>3</th>
      <td>test/1001837.jpg</td>
      <td>basketball</td>
    </tr>
    <tr>
      <th>4</th>
      <td>test/1002845.jpg</td>
      <td>table_tennis</td>
    </tr>
    <tr>
      <th>5</th>
      <td>test/1002915.jpg</td>
      <td>waterpolo</td>
    </tr>
    <tr>
      <th>6</th>
      <td>test/1004138.jpg</td>
      <td>skiing</td>
    </tr>
    <tr>
      <th>7</th>
      <td>test/1004719.jpg</td>
      <td>waterpolo</td>
    </tr>
    <tr>
      <th>8</th>
      <td>test/1004798.jpg</td>
      <td>waterpolo</td>
    </tr>
    <tr>
      <th>9</th>
      <td>test/1004986.jpg</td>
      <td>waterpolo</td>
    </tr>
  </tbody>
</table>
</div>


```python
submission.to_csv('./submission.csv', index=False)
```

There are a lot of other techniques that could have been used as well, but I didn't have more time for this challenge. PyTorch has SEResNext and SENet implementations and pre-trained models as well which could get even better results in theory.

![](/assets/images/20190520/kaggle.png)

Congrats for all the others as well since this competition showed me that there are quiet a lot of people how are very proficient in this field and have outstanding skills.

## @Regards, Alex