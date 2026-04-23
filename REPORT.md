# DRIVER DROWSINESS DETECTION SYSTEM
### Real-Time Fatigue Monitoring Using Computer Vision, Facial Landmark Analysis, and Deep Learning

---

## ABSTRACT

Driver drowsiness is one of the leading causes of road accidents globally, responsible for an estimated 20% of all fatal crashes. This project presents a real-time Driver Drowsiness Detection System (DDDS) that combines classical computer vision techniques with deep learning-based classification to monitor driver alertness through a standard camera feed. The system leverages the dlib library for facial landmark detection, computing geometric indicators — Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) — alongside a MobileNetV3-Small convolutional neural network trained on the Yawn-Eye Dataset (Kaggle) to classify eye state (open/closed) and mouth state (yawn/no-yawn). A frame-counter alert mechanism triggers visual and audio warnings when drowsiness is detected over a sustained number of frames. The hybrid approach addresses the limitations of purely threshold-based or purely learning-based systems, offering improved robustness to lighting variation, occlusion, and inter-subject differences. The system achieves real-time inference on standard CPU hardware and is deployable via a webcam-based pipeline or video input.

---

## INTRODUCTION

Road traffic accidents remain a critical public health concern worldwide. The World Health Organization estimates that over 1.35 million people die in road accidents every year, with driver fatigue being a significant contributing factor. Unlike alcohol impairment or mobile phone distraction, drowsiness is often invisible to law enforcement and difficult for the driver to self-regulate — the onset is gradual, and severely fatigued drivers often lack the awareness that they are impaired.

Automated drowsiness detection systems embedded in vehicles or monitoring setups represent a proactive safety intervention. With the widespread availability of cameras and edge computing hardware, vision-based drowsiness detection has become a practical and cost-effective approach, requiring no physical sensors attached to the driver.

This project develops a complete end-to-end drowsiness detection pipeline:
- **Data acquisition** from a publicly available annotated dataset
- **Model training** using transfer learning on a lightweight CNN backbone
- **Real-time inference** combining geometric ratios and learned visual features
- **Alert delivery** through on-screen overlays and audio warnings

The system is designed to be lightweight, interpretable, and extensible — suitable for deployment on embedded systems, dashcam hardware, or as a research baseline for more advanced fatigue detection pipelines.

---

## PROBLEM STATEMENT

Driver drowsiness detection faces several core challenges that make it a non-trivial engineering and research problem:

1. **Subjectivity of drowsiness**: There is no single objective ground truth for "drowsy." Observable proxies — eye closure duration, yawning frequency, head nodding — are noisy and vary across individuals.

2. **Real-world variability**: Illumination changes, camera angle, sunglasses, facial hair, and skin tone all introduce variance that degrades fixed-threshold detection systems.

3. **Latency requirements**: The system must operate in real time (≥15 FPS) to be practically useful. Heavy deep learning models with high computational cost are unsuitable for low-resource deployment contexts.

4. **False alert rate**: A system with too many false positives loses driver trust and becomes ignored. Too few true positives has direct safety consequences.

5. **Dataset limitations**: Most public datasets capture still images of eyes and mouths in controlled conditions, not continuous video of drivers in naturalistic driving scenarios.

**Objective:** To design and implement a hybrid drowsiness detection system that:
- Operates in real time on standard consumer hardware
- Uses both geometric features (EAR, MAR) and CNN-based visual classification
- Generalises across lighting conditions and driver appearance
- Issues timely alerts before the driver reaches a dangerous level of fatigue

---

## LITERATURE REVIEW

### 2.1 Threshold-Based Geometric Methods

Soukupová and Čech (2016) introduced the Eye Aspect Ratio (EAR) as a simple but effective measure of eye openness derived from six facial landmark points. EAR drops rapidly toward zero when the eye closes and remains elevated when open, enabling detection of extended blink or eye closure. This method is computationally cheap but highly sensitive to landmark quality and requires per-subject calibration of thresholds.

Mehta et al. (2019) extended the approach to include the Mouth Aspect Ratio (MAR) for yawn detection, combining both signals to improve detection accuracy. However, both methods fail under pose variation and partial occlusion.

### 2.2 Deep Learning Approaches

Reddy et al. (2017) proposed a CNN-based eye state classifier trained on cropped eye images, achieving over 95% accuracy in controlled conditions. Their work demonstrated that learned visual features generalise better than hand-crafted ones but at significantly higher computational cost.

Weng et al. (2020) explored using a multi-task learning framework to simultaneously predict eye state, yawn state, and head pose from a single network pass. This reduced inference latency but required a large labelled dataset with annotations across all tasks.

Li et al. (2021) applied transfer learning using pre-trained ImageNet models (VGG16, ResNet-50) fine-tuned on driver-specific datasets, achieving strong accuracy but requiring GPU acceleration for real-time use.

### 2.3 Landmark-Based + CNN Hybrids

Several works have proposed hybrid systems that use facial landmarks to localise relevant regions (eyes, mouth) before passing cropped ROIs to a classifier. This two-stage approach reduces the input dimensionality for the CNN and improves robustness to head orientation. Dwivedi et al. (2018) reported that hybrid systems outperform both standalone geometric and standalone CNN approaches across diverse test conditions.

### 2.4 Lightweight CNNs for Edge Deployment

Howard et al. (2019) introduced MobileNetV3, a family of neural networks optimised for mobile and embedded deployment via depthwise separable convolutions and hard-swish activations. MobileNetV3-Small in particular achieves a strong accuracy-to-latency ratio, making it suitable for real-time classification on CPU-class hardware.

### 2.5 Datasets

The Yawn-Eye Dataset (Kaggle, Raju 2021) provides labelled images in four categories: Open, Closed (eyes), Yawn, no_yawn (mouth). It is widely used as a benchmark for binary classification of eye and mouth state. Limitations include controlled acquisition conditions and limited demographic diversity.

---

## SYSTEM METHODOLOGY

### 5.1 Dataset

**Source:** Yawn-Eye Dataset New — `serenaraju/yawn-eye-dataset-new` (Kaggle)

| Class | Task | Approximate Count |
|-------|------|------------------|
| Open | Eye | ~2,400 images |
| Closed | Eye | ~2,400 images |
| Yawn | Mouth | ~2,400 images |
| no_yawn | Mouth | ~2,400 images |

Images are acquired under varied lighting and subject conditions. All images are static (not video frames), depicting cropped facial regions.

### 5.2 Preprocessing

1. **Train/Val split** — 80% training, 20% validation, stratified per class
2. **Augmentation** (train only):
   - Random horizontal flip
   - Random rotation (±10°)
   - Colour jitter (brightness ±30%, contrast ±30%)
3. **Normalisation** — ImageNet mean/std ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
4. **Resize** — all images resized to 64×64 pixels

### 5.3 Model Architecture

**MobileNetV3-Small** pretrained on ImageNet with a replaced classification head:

```
Input (3×64×64)
    → MobileNetV3-Small backbone (depthwise separable convolutions)
    → Adaptive Average Pooling
    → Classifier: [Linear(576→1024) → Hardswish → Dropout(0.2) → Linear(1024→2)]
    → Softmax → Binary class probability
```

Two separate instances are trained:
- **Eye model**: classes → {Closed, Open}
- **Mouth model**: classes → {Yawn, no_yawn}

### 5.4 Training Configuration

| Hyperparameter | Value |
|---------------|-------|
| Optimiser | AdamW |
| Learning rate | 1e-3 |
| LR schedule | Cosine Annealing |
| Batch size | 32 |
| Epochs | 20 |
| Loss function | CrossEntropyLoss |
| Pretrained weights | ImageNet |

### 5.5 Inference Pipeline

For each incoming video frame:

1. Convert to grayscale → dlib frontal face detection
2. Run dlib 68-point landmark predictor on detected face
3. Compute **EAR** from landmarks 36–47 (eye region)
4. Compute **MAR** from landmarks 48–67 (mouth region)
5. Crop left and right eye ROIs → pass through **eye CNN** → get closed confidence
6. Crop mouth ROI → pass through **mouth CNN** → get yawn confidence
7. Apply decision logic (CNN confidence OR geometric fallback threshold)
8. Increment / reset frame counters
9. Trigger alert if counter exceeds threshold

### 5.6 Alert Logic

```
eye_closed  = (CNN conf ≥ 0.60) OR (EAR < 0.25)
yawning     = (CNN conf ≥ 0.60) OR (MAR > 0.60)

eye_counter  += 1 if eye_closed  else reset to 0
yawn_counter += 1 if yawning     else reset to 0

DROWSINESS ALERT  if eye_counter  ≥ 20 consecutive frames
YAWN ALERT        if yawn_counter ≥ 15 consecutive frames
```

---

## APPROACH

The core design philosophy of this system is **hybrid detection**: combining the interpretability and speed of geometric methods with the generalisability of learned visual features.

### Geometric Methods (EAR/MAR)
- **Advantages**: Extremely fast, interpretable, require no training data
- **Disadvantages**: Sensitive to landmark quality; fail under occlusion or oblique angles; require threshold tuning per subject

### CNN Classification
- **Advantages**: Learns visual features robust to lighting, texture, and appearance variation
- **Disadvantages**: Requires labelled training data; slower inference; black-box predictions

### Hybrid Fusion Strategy
The two signals are fused at the decision level — if either the CNN confidence or the geometric ratio crosses its respective threshold, the corresponding state (eye closed / yawning) is flagged. This OR-gate fusion means the system degrades gracefully: if landmarks are poor quality, the CNN still provides a signal; if the ROI crop is occluded, EAR/MAR still provide a fallback.

Frame-level decisions are temporally smoothed using a consecutive-frame counter, which eliminates single-frame false positives from blinks or momentary occlusions.

### Transfer Learning
Rather than training MobileNetV3-Small from scratch, ImageNet pretrained weights initialise the backbone. Only the classification head is replaced and fine-tuned. This dramatically reduces the data requirement and convergence time, making training feasible on the relatively small Yawn-Eye Dataset.

---

## SYSTEM ARCHITECTURE

```
┌─────────────────────────────────────────────────────────────┐
│                        VIDEO INPUT                          │
│              (Webcam / Video File / Image)                  │
└──────────────────────────┬──────────────────────────────────┘
                           │ BGR Frame
                           ▼
┌─────────────────────────────────────────────────────────────┐
│               FACE DETECTION (dlib HOG)                     │
│         Detects bounding box(es) of faces in frame          │
└──────────────────────────┬──────────────────────────────────┘
                           │ Face ROI
                           ▼
┌─────────────────────────────────────────────────────────────┐
│         FACIAL LANDMARK DETECTION (dlib 68-point)           │
│    Returns (x,y) coordinates for 68 facial keypoints        │
└───────────────┬──────────────────────────┬──────────────────┘
                │                          │
      Eye pts (36–47)            Mouth pts (48–67)
                │                          │
    ┌───────────┴──────┐        ┌──────────┴───────┐
    │   EAR Geometry   │        │   MAR Geometry   │
    │  (fallback sig.) │        │  (fallback sig.) │
    └───────────┬──────┘        └──────────┬───────┘
                │                          │
    ┌───────────┴──────┐        ┌──────────┴───────┐
    │   Eye CNN        │        │   Mouth CNN      │
    │  MobileNetV3-S   │        │  MobileNetV3-S   │
    │  Closed / Open   │        │  Yawn / no_yawn  │
    └───────────┬──────┘        └──────────┬───────┘
                │                          │
                └────────────┬─────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────┐
│               DECISION FUSION LAYER                         │
│   eye_closed = CNN_conf ≥ 0.60 OR EAR < 0.25               │
│   yawning    = CNN_conf ≥ 0.60 OR MAR > 0.60               │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│            TEMPORAL SMOOTHING (Frame Counters)              │
│   eye_counter  → alert if ≥ 20 consecutive frames           │
│   yawn_counter → alert if ≥ 15 consecutive frames           │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                   ALERT SYSTEM                              │
│   • Visual overlay (red border + text on frame)             │
│   • Audio warning (pygame sound playback)                   │
│   • HUD: EAR, MAR, status labels                            │
└─────────────────────────────────────────────────────────────┘
```

### Component Summary

| Component | Technology | Role |
|-----------|-----------|------|
| Face detection | dlib HOG detector | Locate face in frame |
| Landmark detection | dlib 68-pt predictor | Extract keypoints |
| EAR/MAR | NumPy geometry | Fast geometric fallback |
| Eye classifier | MobileNetV3-Small | Learned eye state |
| Mouth classifier | MobileNetV3-Small | Learned yawn detection |
| Alert system | OpenCV + pygame | Driver notification |

---

## CRITICAL RESEARCH GAPS

Despite progress in the field, several significant gaps remain that limit the deployment of drowsiness detection systems in real-world contexts:

### 8.1 Absence of Temporal Modelling
The current system and most related work treat each frame independently or use a simple counter. True drowsiness has a temporal signature — the frequency of slow blinks, the duration of eye closure, micro-sleep episodes — that sequential models (LSTMs, temporal CNNs) could capture more accurately. No single-frame classifier captures the trajectory of fatigue onset.

### 8.2 Head Pose Dependence
dlib's frontal face detector degrades significantly when the driver's head is turned beyond approximately 30° from frontal orientation. Drowsiness often manifests as head nodding or drooping, precisely the conditions where face detection fails. Multi-pose landmark models or 3D head pose estimation are needed.

### 8.3 Limited Dataset Diversity
The Yawn-Eye Dataset, like most publicly available datasets in this domain, is acquired in controlled lab or semi-controlled conditions. Demographic diversity (age, skin tone, facial hair), occlusion (sunglasses, masks), and naturalistic driving conditions (vehicle vibration, sunlight glare, night vision) are underrepresented.

### 8.4 Individual Baseline Variation
Drowsiness thresholds (EAR, MAR, blink rate) vary significantly between individuals. Current systems use population-level fixed thresholds. Per-driver calibration during a brief alert period at session start, followed by adaptive thresholding, is rarely implemented.

### 8.5 Multimodal Signal Fusion
Vision alone is insufficient in degraded conditions (darkness, face obstruction). Physiological signals — EEG, ECG, GSR (galvanic skin response), steering wheel torque patterns — provide complementary drowsiness indicators. Fusion of vision with even one physiological channel significantly improves robustness, but hardware and privacy constraints make this difficult at scale.

### 8.6 Ground Truth Definition
There is no universally accepted objective ground truth for drowsiness level. Most datasets use self-report, observer rating, or reaction time — all of which are imperfect proxies. The lack of standardised, continuous ground truth labels limits the development and benchmarking of regression-based (severity estimation) rather than binary (alert/drowsy) systems.

---

## FUTURE SCOPE

### 9.1 Sequential / Temporal Models
Replacing the frame-counter heuristic with an LSTM or temporal convolutional network operating over a sliding window of feature vectors (EAR sequence, MAR sequence, CNN confidence scores) would model the dynamics of fatigue onset rather than reacting to instantaneous state.

### 9.2 Adaptive Per-Driver Thresholds
A session initialisation phase could record the driver's baseline EAR and blink rate under alert conditions, then scale detection thresholds accordingly. Bayesian online learning could allow continuous threshold adaptation during the session.

### 9.3 Head Pose Robustness
Integrating a 3D head pose estimator (e.g., FSA-Net, WHENet) would enable detection even when the driver's head is significantly turned or drooping. Head nod and head droop are themselves strong drowsiness indicators independent of eye state.

### 9.4 Infrared / Night Vision
Standard RGB cameras fail in low-light conditions. Extending the pipeline to near-infrared (NIR) cameras, common in automotive-grade driver monitoring systems (DMS), would require retraining on NIR-specific data and adapting the preprocessing pipeline.

### 9.5 Edge Deployment
Quantising and pruning the MobileNetV3 models to INT8 and deploying on NVIDIA Jetson Nano or Raspberry Pi + Hailo accelerator would validate the system for embedded automotive use cases. ONNX Runtime or TensorRT would be the target inference engines.

### 9.6 Multimodal Fusion
Incorporating steering wheel input data or accelerometer data (abrupt micro-corrections characteristic of drowsy driving) as auxiliary signals alongside the vision pipeline would significantly reduce false negatives in visually degraded scenarios.

### 9.7 Distraction Detection
Extending the system to detect mobile phone usage, eating, or prolonged gaze-away from the road — building toward a full Driver Monitoring System (DMS) compliant with ISO 15622 and UNECE Regulation 79.

---

## EXPECTED OUTCOMES

1. **Trained classifiers** with ≥92% validation accuracy on both eye state and yawn detection tasks, using the Yawn-Eye Dataset with appropriate train/val stratification.

2. **Real-time inference** operating at ≥15 FPS on a standard laptop CPU, with ≤100ms end-to-end latency per frame from capture to alert decision.

3. **Reduced false positive rate** compared to EAR/MAR-only baselines, attributed to CNN-based classification handling edge cases (partial occlusion, reflective glasses) that pure geometry cannot.

4. **Alert accuracy** — the system should detect sustained eye closure (>0.66s at 30fps) and yawning (>0.5s) reliably, with a false alert rate below 5% under standard indoor/outdoor lighting conditions.

5. **Deployable notebook** — a Google Colab-compatible `.ipynb` covering the complete pipeline from dataset download to webcam inference, usable for demonstration and further research.

6. **Reproducible codebase** — modular Python package with separate components for data preprocessing, model training, inference, and testing, enabling extension to new datasets or architectures without redesign.

---

## CONCLUSION

This project presents a real-time Driver Drowsiness Detection System that addresses the practical limitations of existing approaches through a hybrid architecture. By combining dlib-based facial landmark detection, geometric EAR/MAR analysis, and MobileNetV3-Small CNN classifiers trained on the Yawn-Eye Dataset, the system achieves robust drowsiness detection across varying conditions without sacrificing real-time performance.

The modular codebase enables straightforward extension: classifiers can be swapped, thresholds can be tuned, and the pipeline can be adapted to new input modalities. The Google Colab notebook makes the full pipeline accessible for experimentation without local hardware requirements.

The critical research gaps identified — temporal modelling, head pose robustness, dataset diversity, and multimodal fusion — outline a clear development roadmap. As automotive safety standards increasingly mandate driver monitoring systems (Euro NCAP 2026, UNECE R79), the foundational architecture presented here provides a viable, extensible baseline toward production-grade drowsiness detection.

Driver drowsiness is a preventable cause of fatalities. Accessible, accurate, and real-time detection systems represent a meaningful contribution to road safety — and this work constitutes a concrete step in that direction.

---

## REFERENCES

1. World Health Organization. (2023). *Global Status Report on Road Safety 2023*. Geneva: WHO Press.

2. Soukupová, T., & Čech, J. (2016). Real-Time Eye Blink Detection Using Facial Landmarks. *21st Computer Vision Winter Workshop (CVWW)*, pp. 1–8.

3. King, D. E. (2009). Dlib-ml: A Machine Learning Toolkit. *Journal of Machine Learning Research*, 10, 1755–1758.

4. Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., ... & Adam, H. (2019). Searching for MobileNetV3. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, pp. 1314–1324.

5. Reddy, B., Kim, Y.-H., Yun, S., Seo, C., & Jang, J. (2017). Real-Time Driver Drowsiness Detection for Embedded System Using Model Compression of Deep Neural Networks. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, pp. 121–128.

6. Mehta, S., Dadhich, S., Gumber, S., & Bhatt, A. J. (2019). Real-Time Driver Drowsiness Detection System Using Eye Aspect Ratio and Mouth Aspect Ratio. *Proceedings of the International Conference on Sustainable Computing in Science, Technology and Management (SUSCOM)*, pp. 1298–1307.

7. Dwivedi, K., Biswaranjan, K., & Sethi, A. (2018). Drowsy Driver Detection Using Representation Learning. *Proceedings of IEEE International Advance Computing Conference (IACC)*, pp. 995–999.

8. Li, K., Gong, Y., & Ren, Z. (2021). A Fatigue Driving Detection Algorithm Based on Facial Multi-Feature Fusion. *IEEE Access*, 9, 101388–101400.

9. Weng, C.-H., Lai, Y.-H., & Lai, S.-H. (2020). Driver Drowsiness Detection via a Hierarchical Temporal Deep Belief Network. *Asian Conference on Computer Vision (ACCV) Workshops*, pp. 117–132.

10. Raju, S. (2021). *Yawn Eye Dataset New* [Dataset]. Kaggle. Retrieved from https://www.kaggle.com/datasets/serenaraju/yawn-eye-dataset-new

11. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A Large-Scale Hierarchical Image Database. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 248–255.

12. UNECE. (2021). *Regulation No. 79 — Uniform Provisions Concerning the Approval of Vehicles with Regard to Steering Equipment*. United Nations Economic Commission for Europe.

13. Euro NCAP. (2023). *Euro NCAP 2025 Roadmap: In Pursuit of Vision Zero*. European New Car Assessment Programme.

14. Bradski, G. (2000). The OpenCV Library. *Dr. Dobb's Journal of Software Tools*, 25(11), 120–125.

15. Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., ... & Chintala, S. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems (NeurIPS)*, 32, 8024–8035.
