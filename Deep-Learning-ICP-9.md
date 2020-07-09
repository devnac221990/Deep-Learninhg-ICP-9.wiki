# Program 1

1.using the history object in the source code, plot the loss and accuracy for both training data and validation data. 

# Program Description:

1. we start by importing various libraries to read the data and load the data from mnist and then do further analysis of the image from the data.
2. After that, we will scale the values to be between 0 and 1. We won't do feature normalization where we make sure we have 0 mean since each feature is of the same scale. 
3. Dividing by 255.0 is to scale the data. We would then reshape the training and test set to meet the requirements of TensorFlow and Keras.
4. We will then add the sequential model and add dense layers, input layer, output layer and middle layer with relu activation code. 
5. we convert each image of shape 28*28 to 784 dimensional which will be fed to the network as a single feature
6. convert data to float and scale values between 0 and 1
7. We use one hot encoding  to change the labels from integer to categorical.
8. Then the next step is to evaluate the accuracy of the data.
9 the final step is to plot the graph for the loss and accuracy of both training data and validation data. 

# Program/ Source Code:

from keras import Sequential
from keras.datasets import mnist
import numpy as np
from keras.layers import Dense
from keras.utils import to_categorical
from tensorflow.keras import layers
import matplotlib.pyplot as plt
(train_images,train_labels),(test_images, test_labels) = mnist.load_data()
print(train_images.shape[1:])
-process the data
-convert each image of shape 28*28 to 784 dimensional which will be fed to the network as a single feature
dimData = np.prod(train_images.shape[1:])
print(dimData)
train_data = train_images.reshape(train_images.shape[0],dimData)
test_data = test_images.reshape(test_images.shape[0],dimData)
-convert data to float and scale values between 0 and 1
train_data = train_data.astype('float')
test_data = test_data.astype('float')
-scale data
train_data /=255.0
test_data /=255.0
-change the labels frominteger to one-hot encoding. to_categorical is doing the same thing as LabelEncoder()
train_labels_one_hot = to_categorical(train_labels)
test_labels_one_hot = to_categorical(test_labels)
-creating network
model = Sequential()
model.add(Dense(512, activation='relu', input_shape=(dimData,)))
model.add(Dense(512, activation='relu'))
model.add(Dense(512, activation='relu'))
model.add(Dense(512, activation='relu'))
model.add(Dense(10, activation='softmax'))

model.compile(optimizer='rmsprop', loss='categorical_crossentropy', metrics=['accuracy'])
history = model.fit(train_data, train_labels_one_hot, batch_size=256, epochs=10, verbose=1,
                   validation_data=(test_data, test_labels_one_hot))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='accuracy')
plt.plot(history.history['val_accuracy'], label='val_accuracy')
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend(loc='lower right')

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend(loc='lower right')

plt.tight_layout()
plt.show()

# Output:

52224/60000 [=========================>....] - ETA: 0s - loss: 0.0204 - accuracy: 0.9944
52992/60000 [=========================>....] - ETA: 0s - loss: 0.0203 - accuracy: 0.9944
53760/60000 [=========================>....] - ETA: 0s - loss: 0.0208 - accuracy: 0.9944
54528/60000 [==========================>...] - ETA: 0s - loss: 0.0208 - accuracy: 0.9944
55296/60000 [==========================>...] - ETA: 0s - loss: 0.0208 - accuracy: 0.9944
56064/60000 [===========================>..] - ETA: 0s - loss: 0.0212 - accuracy: 0.9943
56832/60000 [===========================>..] - ETA: 0s - loss: 0.0212 - accuracy: 0.9943
57600/60000 [===========================>..] - ETA: 0s - loss: 0.0212 - accuracy: 0.9943
58368/60000 [============================>.] - ETA: 0s - loss: 0.0211 - accuracy: 0.9943
59136/60000 [============================>.] - ETA: 0s - loss: 0.0210 - accuracy: 0.9944
59904/60000 [============================>.] - ETA: 0s - loss: 0.0208 - accuracy: 0.9944
# 60000/60000 [==============================] - 6s 93us/step - loss: 0.0209 - accuracy: 0.9944 - val_loss: 0.1612 - val_accuracy: 0.9763


# Program 2:

2. Plot one of the images in the test data, and then do inferencing to check what is the prediction of the model on that single image in the test data

# Program Description:

1. we start by importing various libraries to read the data and load the data from mnist and then do further analysis of the image from the data.
2. After that, we will scale the values to be between 0 and 1. We won't do feature normalization where we make sure we have 0 mean since each feature is of the same scale. 
3. Dividing by 255.0 is to scale the data. We would then reshape the training and test set to meet the requirements of TensorFlow and Keras.
4. We will then add the sequential model and add dense layers, input layer, output layer and middle layer with relu activation code. 
5. we convert each image of shape 28*28 to 784 dimensional which will be fed to the network as a single feature
6. convert data to float and scale values between 0 and 1.
7. We use one hot encoding  to change the labels from integer to categorical.
8. TO evaluate the accuracy of the test data we will use syntax to plot the image from a test data and infer the value predicted by the model.
9. This can be seen in the plot uploaded in the github repository.

# Program/ Source Code:

from keras import Sequential
from keras.datasets import mnist
import numpy as np
from keras.layers import Dense
from keras.utils import to_categorical
from tensorflow.keras import layers
import matplotlib.pyplot as plt



(train_images,train_labels),(test_images, test_labels) = mnist.load_data()

print(train_images.shape[1:])
-process the data
-convert each image of shape 28*28 to 784 dimensional which will be fed to the network as a single feature
dimData = np.prod(train_images.shape[1:])
print(dimData)
train_data = train_images.reshape(train_images.shape[0],dimData)
test_data = test_images.reshape(test_images.shape[0],dimData)

-convert data to float and scale values between 0 and 1
train_data = train_data.astype('float')
test_data = test_data.astype('float')
-scale data
train_data /=255.0
test_data /=255.0
-change the labels frominteger to one-hot encoding. to_categorical is doing the same thing as LabelEncoder()
train_labels_one_hot = to_categorical(train_labels)
test_labels_one_hot = to_categorical(test_labels)

-creating network
model = Sequential()
model.add(Dense(512, activation='relu', input_shape=(dimData,)))
model.add(Dense(1000, activation='relu'))
model.add(Dense(1000, activation='relu'))
model.add(Dense(10, activation='softmax'))

model.compile(optimizer='rmsprop', loss='categorical_crossentropy', metrics=['accuracy'])
history = model.fit(train_data, train_labels_one_hot, batch_size=256, epochs=10, verbose=1,
                   validation_data=(test_data, test_labels_one_hot))
test_loss, test_acc = model.evaluate(test_data, test_labels_one_hot)
print("Evaluation result on Test Data : Loss = {}, accuracy = {}".format(test_loss, test_acc))
(train_images,train_labels),(test_images, test_labels) = mnist.load_data()
-display the first image in the training data
plt.imshow(train_images[2,:,:],cmap='gray')
plt.title('Ground Truth : {}'.format(train_labels[2]))
plt.show()
model.predict_classes(test_data[[2],:])

plt.imshow(test_data[[2],:])
plt.show()

Output:

 1568/10000 [===>..........................] - ETA: 0s
 2304/10000 [=====>........................] - ETA: 0s
 3008/10000 [========>.....................] - ETA: 0s
 3776/10000 [==========>...................] - ETA: 0s
 4544/10000 [============>.................] - ETA: 0s
 5312/10000 [==============>...............] - ETA: 0s
 6080/10000 [=================>............] - ETA: 0s
 6816/10000 [===================>..........] - ETA: 0s
 7584/10000 [=====================>........] - ETA: 0s
 8352/10000 [========================>.....] - ETA: 0s
 9088/10000 [==========================>...] - ETA: 0s
 9792/10000 [============================>.] - ETA: 0s
10000/10000 [==============================] - 1s 69us/step
Evaluation result on Test Data : Loss = 0.11551030735712843, accuracy = 0.9807999730110168

# Program 3:

3. We had used 2 hidden layers and relu activation. Try to change the number of hidden layer and the activation to tanh or sigmoid and see what happens

# Program Description:


1. In the program the source code has been provided.
2. The activation code used in relu and the layers used are 2.
3. we change the number of layers to 3 and use activation function like sigmoid and tanh.
4. In the video I have explained how the accuracy changes when tanh activation is used, in wiki page I will describe how the sigmoid function changes the accuracy. 
5. when we use relu activation and 2 dense layers the accuracy is 97.94%
6. When we use sigmoid function with the scaling part and increase the dense layers to 3 the accuracy changes to 97.00 %


# Program/ Source Code:

from keras import Sequential
from keras.datasets import mnist
import numpy as np
from keras.layers import Dense
from keras.utils import to_categorical
from tensorflow.keras import layers
import matplotlib.pyplot as plt


(train_images,train_labels),(test_images, test_labels) = mnist.load_data()

print(train_images.shape[1:])
-process the data
-convert each image of shape 28*28 to 784 dimensional which will be fed to the network as a single feature
dimData = np.prod(train_images.shape[1:])
print(dimData)
train_data = train_images.reshape(train_images.shape[0],dimData)
test_data = test_images.reshape(test_images.shape[0],dimData)

-convert data to float and scale values between 0 and 1
train_data = train_data.astype('float')
test_data = test_data.astype('float')
-scale data
train_data /=255.0
test_data /=255.0
-change the labels frominteger to one-hot encoding. to_categorical is doing the same thing as LabelEncoder()
train_labels_one_hot = to_categorical(train_labels)
test_labels_one_hot = to_categorical(test_labels)

-creating network
model = Sequential()
model.add(Dense(512, activation='sigmoid', input_shape=(dimData,)))
model.add(Dense(512, activation='sigmoid'))
model.add(Dense(512, activation='sigmoid'))
model.add(Dense(10, activation='softmax'))

model.compile(optimizer='rmsprop', loss='categorical_crossentropy', metrics=['accuracy'])
history = model.fit(train_data, train_labels_one_hot, batch_size=256, epochs=10, verbose=1,
                   validation_data=(test_data, test_labels_one_hot))

# Output:

36096/60000 [=================>............] - ETA: 1s - loss: 0.0616 - accuracy: 0.9807
36864/60000 [=================>............] - ETA: 1s - loss: 0.0613 - accuracy: 0.9808
37632/60000 [=================>............] - ETA: 1s - loss: 0.0616 - accuracy: 0.9808
38400/60000 [==================>...........] - ETA: 1s - loss: 0.0610 - accuracy: 0.9810
39168/60000 [==================>...........] - ETA: 1s - loss: 0.0610 - accuracy: 0.9810
39936/60000 [==================>...........] - ETA: 1s - loss: 0.0606 - accuracy: 0.9811
40704/60000 [===================>..........] - ETA: 1s - loss: 0.0607 - accuracy: 0.9809
41472/60000 [===================>..........] - ETA: 1s - loss: 0.0611 - accuracy: 0.9809
42240/60000 [====================>.........] - ETA: 1s - loss: 0.0613 - accuracy: 0.9810
43264/60000 [====================>.........] - ETA: 1s - loss: 0.0610 - accuracy: 0.9811
44032/60000 [=====================>........] - ETA: 1s - loss: 0.0611 - accuracy: 0.9811
44800/60000 [=====================>........] - ETA: 1s - loss: 0.0613 - accuracy: 0.9810
45824/60000 [=====================>........] - ETA: 1s - loss: 0.0620 - accuracy: 0.9808
46848/60000 [======================>.......] - ETA: 0s - loss: 0.0619 - accuracy: 0.9808
47872/60000 [======================>.......] - ETA: 0s - loss: 0.0616 - accuracy: 0.9809
48640/60000 [=======================>......] - ETA: 0s - loss: 0.0617 - accuracy: 0.9807
49408/60000 [=======================>......] - ETA: 0s - loss: 0.0617 - accuracy: 0.9808
50432/60000 [========================>.....] - ETA: 0s - loss: 0.0617 - accuracy: 0.9807
51456/60000 [========================>.....] - ETA: 0s - loss: 0.0614 - accuracy: 0.9808
52480/60000 [=========================>....] - ETA: 0s - loss: 0.0613 - accuracy: 0.9808
53504/60000 [=========================>....] - ETA: 0s - loss: 0.0618 - accuracy: 0.9807
54272/60000 [==========================>...] - ETA: 0s - loss: 0.0619 - accuracy: 0.9806
55040/60000 [==========================>...] - ETA: 0s - loss: 0.0619 - accuracy: 0.9806
55808/60000 [==========================>...] - ETA: 0s - loss: 0.0619 - accuracy: 0.9805
56576/60000 [===========================>..] - ETA: 0s - loss: 0.0617 - accuracy: 0.9805
57344/60000 [===========================>..] - ETA: 0s - loss: 0.0616 - accuracy: 0.9806
58112/60000 [============================>.] - ETA: 0s - loss: 0.0620 - accuracy: 0.9804
58880/60000 [============================>.] - ETA: 0s - loss: 0.0620 - accuracy: 0.9805
59648/60000 [============================>.] - ETA: 0s - loss: 0.0621 - accuracy: 0.9804
60000/60000 [==============================] - 5s 75us/step - loss: 0.0620 - accuracy: 0.9805 - val_loss: 0.1018 - val_accuracy: 0.9700

Process finished with exit code 0

# Program 4:

4.Run the same code without scaling the images, how the accuracy changes?

# Program Description

1. In the program the source code has been provided.
2. The activation code used is relu and the layers used are 2.
3. we change the number of layers to 3 and use activation function like sigmoid and tanh.
4. In the video I have explained how the accuracy changes when tanh activation is used, in wiki page I will describe how the sigmoid function changes the accuracy. 
5. ### when we use relu activation and 2 dense layers the accuracy is 97.94%
6. When we use sigmoid function without the scaling part and increase the dense layers to 3 the accuracy changes to 96.6%

# Program / Source Code:

from keras import Sequential
from keras.datasets import mnist
import numpy as np
from keras.layers import Dense
from keras.utils import to_categorical
from tensorflow.keras import layers
import matplotlib.pyplot as plt



(train_images,train_labels),(test_images, test_labels) = mnist.load_data()

print(train_images.shape[1:])
-process the data
-convert each image of shape 28*28 to 784 dimensional which will be fed to the network as a single feature
dimData = np.prod(train_images.shape[1:])
print(dimData)
train_data = train_images.reshape(train_images.shape[0],dimData)
test_data = test_images.reshape(test_images.shape[0],dimData)

-convert data to float and scale values between 0 and 1
train_data = train_data.astype('float')
test_data = test_data.astype('float')

-change the labels from integer to one-hot encoding. to_categorical is doing the same thing as LabelEncoder()
train_labels_one_hot = to_categorical(train_labels)
test_labels_one_hot = to_categorical(test_labels)

-creating network
model = Sequential()
model.add(Dense(512, activation='sigmoid', input_shape=(dimData,)))
model.add(Dense(512, activation='sigmoid'))
model.add(Dense(512, activation='sigmoid'))
model.add(Dense(10, activation='softmax'))

model.compile(optimizer='rmsprop', loss='categorical_crossentropy', metrics=['accuracy'])
history = model.fit(train_data, train_labels_one_hot, batch_size=256, epochs=10, verbose=1,
                   validation_data=(test_data, test_labels_one_hot))

# Output:

49920/60000 [=======================>......] - ETA: 0s - loss: 0.0911 - accuracy: 0.9708
50688/60000 [========================>.....] - ETA: 0s - loss: 0.0914 - accuracy: 0.9706
51456/60000 [========================>.....] - ETA: 0s - loss: 0.0913 - accuracy: 0.9707
52224/60000 [=========================>....] - ETA: 0s - loss: 0.0911 - accuracy: 0.9709
52992/60000 [=========================>....] - ETA: 0s - loss: 0.0911 - accuracy: 0.9709
53760/60000 [=========================>....] - ETA: 0s - loss: 0.0917 - accuracy: 0.9706
54528/60000 [==========================>...] - ETA: 0s - loss: 0.0917 - accuracy: 0.9707
55552/60000 [==========================>...] - ETA: 0s - loss: 0.0920 - accuracy: 0.9707
56320/60000 [===========================>..] - ETA: 0s - loss: 0.0921 - accuracy: 0.9706
57088/60000 [===========================>..] - ETA: 0s - loss: 0.0919 - accuracy: 0.9706
57856/60000 [===========================>..] - ETA: 0s - loss: 0.0918 - accuracy: 0.9707
58624/60000 [============================>.] - ETA: 0s - loss: 0.0921 - accuracy: 0.9707
59648/60000 [============================>.] - ETA: 0s - loss: 0.0918 - accuracy: 0.9707
60000/60000 [==============================] - 4s 71us/step - loss: 0.0919 - accuracy: 0.9707 - val_loss: 0.1153 - val_accuracy: 0.9667

