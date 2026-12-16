import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/d4057c761ce8878d7ac97a50f62e5b4c474884d1.p', 'rb'))
# 'dynamic': False removed; layer will use default eager/graph execution behavior rather than forced graph mode
data.pop('dynamic', None)
tensorflow.keras.layers.Layer(**data)