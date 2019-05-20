

```python
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import matplotlib.pyplot as plt

import os
print(os.listdir("../input/sportify-physdl/data/"))
```

    ['test', 'LICENSE', 'train_credits.csv', 'sample_submission.csv', 'README', 'train']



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

# The validation generator is constructed from the same object, with the same arguments, only this time from the set apart 10 percent from the files 
valid_generator = train_datagen.flow_from_directory(
        '../input/sportify-physdl/data/train',
        batch_size=32,
        target_size=(224, 224),
        class_mode='categorical',
        subset="validation") # Here we request these files to come from the validation set

# The test generator will stream form the test directory, so formally there is only one class, "test"
test_generator = test_datagen.flow_from_directory(
        '../input/sportify-physdl/data/',
        target_size=(224, 224),
        shuffle=False, # Now we do not want to shuffle the examples. Not at all
        classes=['test'],
        batch_size=200)
```

    Found 2000 images belonging to 10 classes.
    Found 20000 images belonging to 1 classes.



```python
from keras.optimizers import Nadam
from keras.models import load_model
n_adam = Nadam()
```

    WARNING:tensorflow:From /opt/conda/lib/python3.6/site-packages/tensorflow/python/framework/op_def_library.py:263: colocate_with (from tensorflow.python.framework.ops) is deprecated and will be removed in a future version.
    Instructions for updating:
    Colocations handled automatically by placer.


    Using TensorFlow backend.



```python
model50 = load_model('../input/resnext50-from-keras-applications/best_model.hdf5')
model50.compile(loss="categorical_crossentropy", optimizer=n_adam, metrics=["acc"])
model50.summary()
```

    WARNING:tensorflow:From /opt/conda/lib/python3.6/site-packages/keras/backend/tensorflow_backend.py:3445: calling dropout (from tensorflow.python.ops.nn_ops) with keep_prob is deprecated and will be removed in a future version.
    Instructions for updating:
    Please use `rate` instead of `keep_prob`. Rate should be set to `rate = 1 - keep_prob`.
    WARNING:tensorflow:From /opt/conda/lib/python3.6/site-packages/tensorflow/python/ops/math_ops.py:3066: to_int32 (from tensorflow.python.ops.math_ops) is deprecated and will be removed in a future version.
    Instructions for updating:
    Use tf.cast instead.
    WARNING:tensorflow:From /opt/conda/lib/python3.6/site-packages/tensorflow/python/ops/math_grad.py:102: div (from tensorflow.python.ops.math_ops) is deprecated and will be removed in a future version.
    Instructions for updating:
    Deprecated in favor of operator or tf.math.divide.
    _________________________________________________________________
    Layer (type)                 Output Shape              Param #   
    =================================================================
    resnext50 (Model)            (None, 2048)              23048128  
    _________________________________________________________________
    dense_1 (Dense)              (None, 256)               524544    
    _________________________________________________________________
    dropout_1 (Dropout)          (None, 256)               0         
    _________________________________________________________________
    dense_2 (Dense)              (None, 512)               131584    
    _________________________________________________________________
    dropout_2 (Dropout)          (None, 512)               0         
    _________________________________________________________________
    dense_3 (Dense)              (None, 128)               65664     
    _________________________________________________________________
    dense_4 (Dense)              (None, 10)                1290      
    =================================================================
    Total params: 23,771,210
    Trainable params: 17,520,778
    Non-trainable params: 6,250,432
    _________________________________________________________________



```python
model50.evaluate_generator(valid_generator, steps=50, verbose=1)
```

    50/50 [==============================] - 24s 472ms/step





    [0.02711409723153338, 0.991875]




```python
model101 = load_model('../input/resnext101-from-keras-applications/best_model.hdf5')
model101.compile(loss="categorical_crossentropy", optimizer=n_adam, metrics=["acc"])
model101.summary()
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
    Trainable params: 23,495,210
    Non-trainable params: 25,468,864
    __________________________________________________________________________________________________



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
models = [model101, model50, model101] # 2/3 101, 1/3 50

for model in models:
    for tta in range(tta_steps):
        predictions.append(model.predict_generator(test_generator, steps=nb_samples//200, verbose=1))
        test_generator.reset()

pred = np.argmax(np.mean(predictions, axis=0), axis=-1)
```

    100/100 [==============================] - 307s 3s/step
    100/100 [==============================] - 290s 3s/step
    100/100 [==============================] - 285s 3s/step
    100/100 [==============================] - 284s 3s/step
    100/100 [==============================] - 283s 3s/step
    100/100 [==============================] - 282s 3s/step
    100/100 [==============================] - 287s 3s/step
    100/100 [==============================] - 292s 3s/step
    100/100 [==============================] - 288s 3s/step
    100/100 [==============================] - 269s 3s/step
    100/100 [==============================] - 265s 3s/step
    100/100 [==============================] - 266s 3s/step
    100/100 [==============================] - 263s 3s/step
    100/100 [==============================] - 264s 3s/step
    100/100 [==============================] - 265s 3s/step
    100/100 [==============================] - 266s 3s/step
    100/100 [==============================] - 263s 3s/step
    100/100 [==============================] - 263s 3s/step
    100/100 [==============================] - 286s 3s/step
    100/100 [==============================] - 284s 3s/step
    100/100 [==============================] - 283s 3s/step
    100/100 [==============================] - 278s 3s/step
    100/100 [==============================] - 287s 3s/step
    100/100 [==============================] - 285s 3s/step
    100/100 [==============================] - 287s 3s/step
    100/100 [==============================] - 292s 3s/step
    100/100 [==============================] - 290s 3s/step



```python
pred.shape
```




    (20000,)




```python
print(valid_generator.class_indices) #The class names are returned as a name-index mapping. We have to invert it

inv_map = {v: k for k, v in valid_generator.class_indices.items()}
print(inv_map)

submission = pd.DataFrame(data= {'ID': test_generator.filenames , 'sport' : pred} )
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
