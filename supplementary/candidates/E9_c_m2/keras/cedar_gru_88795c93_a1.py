import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/88795c931609bdec5adb841ced6c291ecf3783a9.p', 'rb'))
# time_major removed: inputs now follow [batch, time, feature] layout instead of [time, batch, feature]
data.pop('time_major', None)
tensorflow.keras.layers.GRU(**data)