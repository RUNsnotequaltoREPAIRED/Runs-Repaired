from keras.models import Sequential
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense
from keras.regularizers import l2

def build_fixed_model(input_shape=(32, 32, 3), num_classes=10, l2_value=1e-4):
    # Ensure the regularization strength is always a valid non-negative float
    l2_value = max(0.0, float(l2_value))

    model = Sequential()
    model.add(Input(shape=input_shape))
    model.add(Conv2D(32, (3, 3), activation='relu', padding='same',
                     kernel_regularizer=l2(l2_value)))
    model.add(MaxPooling2D((2, 2)))
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same',
                     kernel_regularizer=l2(l2_value)))
    model.add(MaxPooling2D((2, 2)))
    model.add(Flatten())
    model.add(Dense(128, activation='relu',
                    kernel_regularizer=l2(l2_value)))
    model.add(Dense(num_classes, activation='softmax'))
    return model
build_fixed_model()
