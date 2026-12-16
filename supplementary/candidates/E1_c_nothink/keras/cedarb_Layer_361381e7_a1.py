import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/361381e732859216bf5380d280b6e3e404d1157c.p', 'rb'))
# Removed argument 'name' (string) caused a TypeError; layer will use its default auto-generated name.
del data['name']
tensorflow.keras.layers.Layer(**data)