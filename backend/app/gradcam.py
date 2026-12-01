import base64, io
import cv2, numpy as np, tensorflow as tf
from PIL import Image
from .model_loader import state

def create_gradcam(tensor, original: Image.Image, class_index: int):
    if not state.gradcam_layer: return None
    try:
        layer = state.model.get_layer(state.gradcam_layer)
        grad_model = tf.keras.Model(state.model.inputs, [layer.output, state.model.output])
        with tf.GradientTape() as tape:
            conv, predictions = grad_model(tensor)
            target = predictions[:, 0] if predictions.shape[-1] == 1 else predictions[:, class_index]
        grads = tape.gradient(target, conv)
        heatmap = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.reduce_sum(conv[0] * heatmap, axis=-1)
        heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + tf.keras.backend.epsilon())
        heatmap = cv2.resize(heatmap.numpy(), original.size)
        colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        base = np.asarray(original.convert("RGB"))
        overlay = cv2.addWeighted(base, .58, colored, .42, 0)
        def encoded(data):
            buf=io.BytesIO(); Image.fromarray(data).save(buf, format="PNG")
            return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        return {"heatmap_image": encoded(colored), "gradcam_image": encoded(overlay)}
    except Exception:
        return None
