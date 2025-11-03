'''
PyPower Projects
Emotion Detection Using AI
'''

#USAGE : python test.py

from keras.models import load_model
from time import sleep
from keras.preprocessing.image import img_to_array
from keras.preprocessing import image
import cv2
import numpy as np

face_classifier = cv2.CascadeClassifier('./haarcascade_frontalface_default.xml')

# Try to load the full model; if that fails (Keras serialization mismatch),
# rebuild the architecture from the saved model_config and load weights.
try:
    classifier = load_model('./Emotion_Detection.h5')
except Exception as e:
    print('load_model failed, attempting reconstructed load:', e)
    # Reconstruct model from model_config stored in the HDF5 file
    import h5py, json
    from tensorflow.keras import layers as L
    from tensorflow.keras.models import Sequential

    h5_path = './Emotion_Detection.h5'
    with h5py.File(h5_path, 'r') as f:
        mc = f.attrs.get('model_config')
        if isinstance(mc, bytes):
            mc = mc.decode('utf-8')
        model_dict = json.loads(mc)

    layers_cfg = model_dict['config']['layers']
    model = Sequential(name=model_dict['config'].get('name','reconstructed'))
    first = True
    for layer in layers_cfg:
        cls = layer['class_name']
        cfg = layer['config']
        name = cfg.get('name')
        if cls == 'Conv2D':
            params = dict(filters=cfg['filters'], kernel_size=tuple(cfg['kernel_size']), strides=tuple(cfg.get('strides',(1,1))), padding=cfg.get('padding','valid'), data_format=cfg.get('data_format',None), dilation_rate=tuple(cfg.get('dilation_rate',(1,1))), use_bias=cfg.get('use_bias',True), name=name)
            if first:
                params['input_shape'] = (48,48,1)  # Single channel grayscale input
                first = False
            activation = cfg.get('activation')
            if activation:
                params['activation'] = activation
            model.add(L.Conv2D(**params))
        elif cls == 'Activation':
            act = cfg.get('activation')
            model.add(L.Activation(act, name=name))
        elif cls == 'BatchNormalization':
            model.add(L.BatchNormalization(name=name))
        elif cls == 'MaxPooling2D':
            pool_size = tuple(cfg.get('pool_size',(2,2)))
            model.add(L.MaxPooling2D(pool_size=pool_size, name=name))
        elif cls == 'Dropout':
            model.add(L.Dropout(rate=cfg.get('rate',0.5), name=name))
        elif cls == 'Flatten':
            model.add(L.Flatten(name=name))
        elif cls == 'Dense':
            units = cfg.get('units')
            model.add(L.Dense(units, name=name))
        else:
            print('Warning: Unsupported layer', cls)

    # load weights
    model.load_weights(h5_path)
    classifier = model

class_labels = ['Angry','Happy','Neutral','Sad','Surprise']

cap = cv2.VideoCapture(0)



while True:
    # Grab a single frame of video
    ret, frame = cap.read()
    labels = []
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray,1.3,5)

    for (x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)
        roi_gray = gray[y:y+h,x:x+w]
        # Keep grayscale and resize to 48x48
        # Enhance preprocessing
        roi_gray = cv2.resize(roi_gray,(48,48),interpolation=cv2.INTER_AREA)
        # Improve contrast using histogram equalization
        roi_gray = cv2.equalizeHist(roi_gray)
        
        if np.sum([roi_gray])!=0:
            # Normalize to [0,1] range
            roi = roi_gray.astype('float')/255.0
            # Convert to array and add batch dimension
            roi = img_to_array(roi)
            roi = np.expand_dims(roi,axis=0)
            # Ensure channel dimension is last
            roi = roi.reshape(roi.shape[0], 48, 48, 1)

        # make a prediction on the ROI, then lookup the class

            preds = classifier.predict(roi)[0]
            
            # Print predictions for all emotions with percentages
            print("\nEmotion Predictions:")
            sorted_preds = sorted(zip(preds, class_labels), reverse=True)
            
            # Get primary emotion (highest confidence)
            primary_emotion = sorted_preds[0][1]
            primary_confidence = sorted_preds[0][0] * 100
            
            # Print all predictions to console
            for pred, emotion in sorted_preds:
                confidence = pred * 100
                print(f"{emotion}: {confidence:.2f}%")
                
            print(f"\nPrimary Emotion: {primary_emotion} ({primary_confidence:.2f}%)")
            
            # Display the primary emotion prominently
            main_text = f"{primary_emotion}: {primary_confidence:.1f}%"
            
            # Draw a filled rectangle behind text for better visibility
            text_size = cv2.getTextSize(main_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
            cv2.rectangle(frame, (x, y-50), (x + text_size[0], y-10), (0, 0, 0), -1)
            
            # Draw the main emotion text
            cv2.putText(frame, main_text, (x, y-15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            
            # Draw face rectangle with color based on confidence
            confidence_color = (0, min(255, int(255 * (primary_confidence/70))), 0)
            cv2.rectangle(frame,(x,y),(x+w,y+h), confidence_color, 2)
            # Main label is handled in the code above
        else:
            cv2.putText(frame,'No Face Found',(20,60),cv2.FONT_HERSHEY_SIMPLEX,2,(0,255,0),3)
        print("\n\n")
    cv2.imshow('Emotion Detector',frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


























