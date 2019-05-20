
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

    ['waterpolo', 'basketball', 'running', 'volleyball', 'ice_hockey', 'cycling', 'skiing', 'badminton', 'tennis', 'table_tennis']


    Using TensorFlow backend.





    'channels_last'



Keras is already supporting pre-trained algorithms, however, since the Tensorflow 2.0 API builds on top of Keras its developement is happening differently as before. The applications are moved to `keras_application` a new GitHub [repository](https://github.com/keras-team/keras-applications) that is injected into the main package. It is the way in 2019 to migrate from the monilit structure to microservices and that is what being done for Keras.


```python
def random_crop(img, random_crop_size):
    # Note: image_data_format is 'channel_last'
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
], random_order=True) # apply augmenters in random order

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

    # Zero-center by mean pixel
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

# Now we set our training generator to read images from the training directory
train_generator = train_datagen.flow_from_directory(
        '../input/data/train', # Az elérési út
        target_size=(250, 250),
        batch_size=64, # Images are not read and sent to the network individually, but in batches
        class_mode='categorical', # We spacify that we wish to use each subfolder in the training directory a s a separate class
        subset="training")

train_generator = crop_generator(train_generator, 224)
train_generator = color_generator(train_generator, seq)

# The validation generator is constructed from the same object, with the same arguments, only this time from the set apart 10 percent from the files 
valid_generator = train_datagen.flow_from_directory(
        '../input/data/train',
        batch_size=32,
        target_size=(224, 224),
        class_mode='categorical',
        subset="validation") # Here we request these files to come from the validation set

# The test generator will stream form the test directory, so formally there is only one class, "test"
test_generator = test_datagen.flow_from_directory(
        '../input/data/',
        target_size=(224, 224),
        shuffle=False, # Now we do not want to shuffle the examples. Not at all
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
from keras.optimizers import RMSprop, Nadam, Adam, SGD

from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

n_adam = Nadam(lr=1e-5, epsilon=1e-7)
rmsProp = RMSprop(lr=0.0001, decay=0.004, epsilon=1e-7)
adam = Adam(amsgrad=True, decay=0.001, lr=0.00001)
sgd = SGD(lr=0.01, decay=1e-6, momentum=0.9, nesterov=True)

earlyStopping = EarlyStopping(monitor='val_acc', patience=10, verbose=1, mode='min')
mcp_save = ModelCheckpoint('best_model.hdf5', save_best_only=True, monitor='val_loss', mode='min')
```

    WARNING:tensorflow:From /opt/conda/lib/python3.6/site-packages/tensorflow/python/framework/op_def_library.py:263: colocate_with (from tensorflow.python.framework.ops) is deprecated and will be removed in a future version.
    Instructions for updating:
    Colocations handled automatically by placer.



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

    WARNING:tensorflow:From /opt/conda/lib/python3.6/site-packages/keras/backend/tensorflow_backend.py:3445: calling dropout (from tensorflow.python.ops.nn_ops) with keep_prob is deprecated and will be removed in a future version.
    Instructions for updating:
    Please use `rate` instead of `keep_prob`. Rate should be set to `rate = 1 - keep_prob`.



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

    WARNING:tensorflow:From /opt/conda/lib/python3.6/site-packages/tensorflow/python/ops/math_ops.py:3066: to_int32 (from tensorflow.python.ops.math_ops) is deprecated and will be removed in a future version.
    Instructions for updating:
    Use tf.cast instead.
    WARNING:tensorflow:From /opt/conda/lib/python3.6/site-packages/tensorflow/python/ops/math_grad.py:102: div (from tensorflow.python.ops.math_ops) is deprecated and will be removed in a future version.
    Instructions for updating:
    Deprecated in favor of operator or tf.math.divide.
    Epoch 1/30
    500/500 [==============================] - 966s 2s/step - loss: 0.5178 - acc: 0.8422 - val_loss: 0.1151 - val_acc: 0.9715
    Epoch 2/30
    500/500 [==============================] - 934s 2s/step - loss: 0.0829 - acc: 0.9781 - val_loss: 0.1035 - val_acc: 0.9735
    Epoch 3/30
    500/500 [==============================] - 917s 2s/step - loss: 0.0382 - acc: 0.9901 - val_loss: 0.1206 - val_acc: 0.9726
    Epoch 4/30
    500/500 [==============================] - 929s 2s/step - loss: 0.0223 - acc: 0.9946 - val_loss: 0.1101 - val_acc: 0.9754
    Epoch 5/30
    500/500 [==============================] - 930s 2s/step - loss: 0.0167 - acc: 0.9953 - val_loss: 0.1266 - val_acc: 0.9742
    Epoch 6/30
    500/500 [==============================] - 935s 2s/step - loss: 0.0110 - acc: 0.9972 - val_loss: 0.1411 - val_acc: 0.9749
    Epoch 7/30
    500/500 [==============================] - 946s 2s/step - loss: 0.0111 - acc: 0.9970 - val_loss: 0.1344 - val_acc: 0.9742
    Epoch 8/30
    500/500 [==============================] - 942s 2s/step - loss: 0.0080 - acc: 0.9982 - val_loss: 0.2310 - val_acc: 0.9610
    Epoch 9/30
    500/500 [==============================] - 936s 2s/step - loss: 0.0064 - acc: 0.9982 - val_loss: 0.2404 - val_acc: 0.9580
    Epoch 10/30
    500/500 [==============================] - 940s 2s/step - loss: 0.0084 - acc: 0.9975 - val_loss: 0.1449 - val_acc: 0.9687
    Epoch 11/30
    500/500 [==============================] - 946s 2s/step - loss: 0.0073 - acc: 0.9981 - val_loss: 0.1837 - val_acc: 0.9652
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
print(history.history.keys())

# "Accuracy"
plt.plot(history.history['acc'])
plt.plot(history.history['val_acc'])
plt.title('Model accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['train', 'validation'], loc='upper left')
plt.show()
```

    dict_keys(['val_loss', 'val_acc', 'loss', 'acc', 'lr'])



![png](output_18_1.png)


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
print(valid_generator.class_indices) #The class names are returned as a name-index mapping. We have to invert it

inv_map = {v: k for k, v in valid_generator.class_indices.items()}
print(inv_map)

submission = pd.DataFrame(data= {'ID': test_generator.filenames , 'sport' : np.argmax(predictions, axis=1)} )
submission = submission.replace(inv_map)

submission.head(n=10)
```

    {'badminton': 0, 'basketball': 1, 'cycling': 2, 'ice_hockey': 3, 'running': 4, 'skiing': 5, 'table_tennis': 6, 'tennis': 7, 'volleyball': 8, 'waterpolo': 9}
    {0: 'badminton', 1: 'basketball', 2: 'cycling', 3: 'ice_hockey', 4: 'running', 5: 'skiing', 6: 'table_tennis', 7: 'tennis', 8: 'volleyball', 9: 'waterpolo'}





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




```python
submission.to_csv('./submission.csv', index=False)
```

However, with all this, i just achieved around 97% accuracy and I wanted to do more. I trained a ResNext50 model as well with the same preprocessing and architecture as it was above. After that I stacked the best models from the ResNext101 and the ResNext50 in 2/3, 1/3 proportion and implemented test time augmentation (TTA). I kept this very basic to not mess up the input test images by a lot because I wanted them to be predicted properly. With this I achived ~98% public score and ~97.7% private score. My algorithm generalized well, I was second on the public leaderboard and lost by 0.1% but won the private leaderbord by ~0.1%.
