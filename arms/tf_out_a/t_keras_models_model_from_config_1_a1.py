import json
import tensorflow as tf

# Task 1: import TensorFlow (2.19)
# Task 2: Generate input data
input_data = tf.random.uniform(shape=[1, 3])

# Task 3: Rebuild layer/model from config
# (tf.keras.models.model_from_config was removed in Keras 3;
#  use model_from_json with a JSON string of the same config)
config = {
    'class_name': 'Dense',
    'config': {
        'kernel_initializer': {'class_name': 'Zeros', 'config': {}},
        'bias_initializer': {'class_name': 'Zeros', 'config': {}},
        'units': 1,
        'activation': 'linear'
    }
}

model = tf.keras.models.model_from_json(json.dumps(config), custom_objects=None)

output = model(input_data)
print(output)