"""The GestureVoice CNN: a small custom convolutional network for 26 ISL letters."""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

from preprocessing import CLASS_NAMES, IMG_SIZE

# BatchNormalization momentum is deliberately raised from the 0.99 default:
# with ~570 steps per epoch the default moving averages need several epochs to
# settle and validation accuracy looks broken (near chance) in epoch 1.
BN_MOMENTUM = 0.9


def _conv_block(x, filters: int, dropout: float = 0.0, pool: bool = False):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=BN_MOMENTUM)(x)
    x = layers.Activation("relu")(x)
    if pool:
        x = layers.MaxPooling2D()(x)
    if dropout:
        x = layers.Dropout(dropout)(x)
    return x


def build_cnn(num_classes: int = len(CLASS_NAMES), img_size: int = IMG_SIZE,
              dropout: float = 0.4) -> keras.Model:
    """Build the classifier.

    The first convolution uses stride 2, which halves the spatial size before
    the expensive stages.  On a CPU-only laptop this is ~4x faster than
    convolving at full resolution and costs nothing in accuracy for 128x128
    inputs.  The rest is a standard small CNN: 32 -> 64 -> 128 filters with
    batch normalisation, max pooling, dropout, global average pooling and a
    dense head with a 26-way softmax.

    ~160k parameters: small enough to train on CPU in a few minutes per epoch,
    large enough to separate 26 visually distinct two-handed hand shapes.
    """
    inputs = keras.Input(shape=(img_size, img_size, 3), name="hand_image")

    # 128x128 -> 64x64 (stride-2 stem keeps the expensive stages at low resolution)
    x = layers.Conv2D(32, 3, strides=2, padding="same", use_bias=False,
                      name="stem_stride2")(inputs)
    x = layers.BatchNormalization(momentum=BN_MOMENTUM)(x)
    x = layers.Activation("relu")(x)

    x = _conv_block(x, 32, pool=True)      # 64x64 -> 32x32
    x = _conv_block(x, 64, pool=False)
    x = _conv_block(x, 64, pool=True)      # 32x32 -> 16x16
    x = _conv_block(x, 128, dropout=dropout / 2, pool=False)  # 16x16
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, use_bias=False)(x)
    x = layers.BatchNormalization(momentum=BN_MOMENTUM)(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout)(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="letter")(x)
    return keras.Model(inputs, outputs, name="gesturevoice_cnn")


def compile_model(model: keras.Model, learning_rate: float = 1e-3,
                  label_smoothing: float = 0.05) -> keras.Model:
    """Compile with sparse categorical cross-entropy and light label smoothing.

    Label smoothing stops the network from driving training accuracy to ~100%,
    which is what made the first training attempt overfit so quickly
    (train 95.9% vs validation 78.1% after two epochs).
    """
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=False,
                                                       label_smoothing=label_smoothing),
        metrics=["accuracy"],
    )
    return model
