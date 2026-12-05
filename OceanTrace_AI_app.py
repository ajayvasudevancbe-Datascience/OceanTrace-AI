)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.subheader("Uploaded image")
    st.image(image, caption=uploaded_file.name, use_container_width=True)

    if st.button("🔍 Analyse Image", type="primary", use_container_width=True):
        try:
            with st.spinner("Loading detector and analysing image..."):
                model = load_detector()
                prediction = model.predict(
                    source=image,
                    conf=confidence,
                    verbose=False
                )[0]

            names = prediction.names
            detections = []

            if prediction.boxes is not None:
                for box in prediction.boxes:
                    class_id = int(box.cls[0].item())
                    label = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
                    score = float(box.conf[0].item())
                    coords = box.xyxy[0].tolist()
                    detections.append({
                        "label": str(label),
                        "confidence": score,
                        "box": [int(round(v)) for v in coords]
                    })

            pollution_detections = [
                item for item in detections if is_pollution_label(item["label"])
            ]

            st.session_state["ocean_result"] = {
                "filename": uploaded_file.name,
                "image": image,
                "detections": detections,
                "pollution_detections": pollution_detections,
                "confidence": confidence
            }

        except Exception as exc:
            st.error(
                "Could not load or run the detector. Check the model repository, "
                "internet access, package installation, and Streamlit system "
                "dependencies."
            )
            st.code(f"{type(exc).__name__}: {exc}")
            with st.expander("Show full technical traceback"):
                import traceback
                st.code(traceback.format_exc())

# -------------------- Results and on-screen report --------------------
if "ocean_result" in st.session_state:
    result = st.session_state["ocean_result"]
    detections = result["detections"]
    pollution_detections = result["pollution_detections"]

    st.divider()
    st.header("📍 Detection results")

    col1, col2, col3 = st.columns(3)
    col1.metric("All detected objects", len(detections))
    col2.metric("Pollution-related matches", len(pollution_detections))
    col3.metric(
        "Visual screening",
        "Possible debris" if pollution_detections else "No matching label"
    )

    annotated = draw_boxes(result["image"], detections)
    st.subheader("Image with detector bounding boxes")
    st.image(annotated, caption="Red boxes show detector predictions", use_container_width=True)

    if detections:
        table = pd.DataFrame([
            {
                "Detected object": item["label"],
                "Confidence": f'{item["confidence"]:.1%}',
                "Possible pollution label": (
                    "Yes" if is_pollution_label(item["label"]) else "No"
                )
            }
            for item in detections
        ])
        st.subheader("Detection details")
        st.dataframe(table, use_container_width=True, hide_index=True)
    else:
        st.info("No objects were detected above the selected confidence threshold.")

    st.divider()
    st.header("📝 AI Analysis Report")
    st.caption("Generated from the detector's actual predictions and displayed directly here.")
    report = build_report(
        filename=result["filename"],
        width=result["image"].width,
        height=result["image"].height,
        detections=detections,
        pollution_detections=pollution_detections,
        threshold=result["confidence"]
    )
    st.markdown(report)

else:
    st.info("Upload an image and select **Analyse Image** to view detections and the report.")




