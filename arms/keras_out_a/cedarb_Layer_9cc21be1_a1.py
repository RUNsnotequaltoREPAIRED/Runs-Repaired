import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/9cc21be1c7f26daaee4648f9fb9c4cfdc945664d.p', 'rb'))
if isinstance(data, dict) and isinstance(data.get('name'), str):
    data['name'] = data['name'].replace('/', '_')
tensorflow.keras.layers.Layer(**data)