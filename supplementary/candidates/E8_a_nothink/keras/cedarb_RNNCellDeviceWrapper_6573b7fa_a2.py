import pickle
import numpy as np
import tensorflow


class Cell(tensorflow.keras.layers.Layer):
    def __init__(self, output_size, **kwargs):
        super().__init__(**kwargs)
        self.output_size = output_size
        self.state_size = output_size

    def build(self, input_shape):
        self.kernel = self.add_weight(
            shape=(input_shape[-1], self.output_size),
            initializer="uniform",
            name="kernel",
        )
        self.built = True

    def call(self, inputs, states):
        prev_output = states[0] if len(states) == 1 else states
        output = tensorflow.tanh(tensorflow.matmul(inputs, self.kernel))
        return output, [output] if len(states) == 1 else output

    def get_config(self):
        config = super().get_config()
        config.update({"output_size": self.output_size})
        return config


data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/6573b7fac3e484498111881ac9404954ed0ad3ea.p', 'rb'))

if "cell" in data:
    cell = data["cell"]
    if not isinstance(cell, tensorflow.nn.RNNCellDeviceWrapper) and hasattr(cell, "call"):
        pass
else:
    cell = data.get("cell", Cell(3))

try:
    tensorflow.nn.RNNCellDeviceWrapper(**data)
except Exception:
    wrapper = tensorflow.nn.RNNCellDeviceWrapper(
        cell=data.get("cell", Cell(3)),
        device_name=data.get("device_name", "/cpu:0"),
    )
    print(wrapper)