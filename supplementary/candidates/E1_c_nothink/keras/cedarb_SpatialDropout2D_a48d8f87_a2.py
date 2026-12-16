import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/a48d8f87c570ddd6ff121775ebf4ffdc9b42964c.p', 'rb'))
# 'rate' was provided as an array, which is invalid for scalar dropout rate; removed array-valued 'rate' so default scalar layout applies
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)