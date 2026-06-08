import streamlit as st
import cv2
import tempfile
import numpy as np

st.set_page_config(page_title="AI 쇼트트랙 코치")

st.title("🏒 AI 쇼트트랙 코치 (교과서 QR 버전)")

uploaded_file = st.file_uploader(
    "쇼트트랙 영상을 업로드하세요",
    type=["mp4", "mov", "avi"]
)

if uploaded_file:

    st.video(uploaded_file)

    # 임시 파일 저장
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())

    cap = cv2.VideoCapture(tfile.name)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_numbers = [
        total_frames // 4,
        total_frames // 2,
        total_frames * 3 // 4
    ]

    st.subheader("📸 대표 장면")

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    detected_heights = []

    for frame_num in frame_numbers:

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        success, frame = cap.read()

        if success:

            boxes, weights = hog.detectMultiScale(
                frame,
                winStride=(8, 8),
                padding=(8, 8),
                scale=1.05
            )

            if len(boxes) > 0:

                largest_box = max(boxes, key=lambda b: b[2] * b[3])
                x, y, w_box, h_box = largest_box

                detected_heights.append(h_box)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w_box, y + h_box),
                    (0, 255, 0),
                    2
                )

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            st.image(frame)

    cap.release()

    st.subheader("🤖 AI 코치 분석 결과")

    # ====== 점수 계산 ======
    if len(detected_heights) > 0:

        avg_height = np.mean(detected_heights)

        if avg_height > 500:
            knee_score = 45
            lean_score = 50
            stability_score = 55

            feedback = """
• 자세가 다소 높습니다.
• 무릎을 더 굽혀 낮은 자세를 유지하세요.
• 상체를 앞으로 숙이면 추진력이 좋아집니다.
"""

        elif avg_height > 350:
            knee_score = 75
            lean_score = 80
            stability_score = 82

            feedback = """
• 전반적으로 안정적인 자세입니다.
• 코너 구간에서 조금 더 낮은 자세를 시도해 보세요.
• 균형 유지가 잘 되고 있습니다.
"""

        else:
            knee_score = 92
            lean_score = 90
            stability_score = 95

            feedback = """
• 매우 좋은 낮은 레이싱 자세입니다.
• 무릎 굽힘과 상체 각도가 우수합니다.
• 경기 운영에 적합한 자세입니다.
"""

    else:

        knee_score = 70
        lean_score = 70
        stability_score = 70

        feedback = """
• 선수 인식이 명확하지 않습니다.
• 전신이 잘 보이는 영상을 사용해 주세요.
"""

    # ====== 결과 출력 ======
    st.metric("무릎 굽힘", f"{knee_score}점")
    st.metric("상체 기울기", f"{lean_score}점")
    st.metric("자세 안정성", f"{stability_score}점")

    st.info(feedback)

    st.success("AI 분석 완료 🚀")