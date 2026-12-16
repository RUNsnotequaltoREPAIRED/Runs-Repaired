import pickle
import numpy as np
import tensorflow
import re

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/04b34235b86790e5646d455bf36dd84bb4d23704.p', 'rb'))

if 'name' in data and isinstance(data['name'], str):
    data['name'] = re.sub(r'[/]', '_', data['name'])

tensorflow.keras.layers.Layer(**data)