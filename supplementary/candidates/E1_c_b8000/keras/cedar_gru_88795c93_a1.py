import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/88795c931609bdec5adb841ced6c291ecf3783a9.p', 'rb'))
# 'time_major' removed (unsupported by this GRU version): inputs/outputs now use batch-major layout (batch, timesteps, features) instead of time-major (timesteps, batch, features)
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)