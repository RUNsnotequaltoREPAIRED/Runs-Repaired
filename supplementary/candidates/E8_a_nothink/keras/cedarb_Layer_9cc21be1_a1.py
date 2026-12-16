import pickle
import re
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/9cc21be1c7f26daaee4648f9fb9c4cfdc945664d.p', 'rb'))

if 'name' in data and isinstance(data['name'], str):
    data['name'] = re.sub(r'/', '', data['name'])
    if data['name'] == '':
        data.pop('name')

tensorflow.keras.layers.Layer(**data)