# Design the Streamlit app architecture
<!-- wayfinder:grilling | status: closed | assignee: agent -->
<!-- blocked-by: 04-benchmark-protocol -->

## Question

How is the Streamlit demo app structured, and how does it communicate with the model served from Colab?

- **API layer on Colab**: what framework serves the model (FastAPI? Flask? Ultralytics built-in serve?)? What does the `/predict` endpoint accept and return (base64 image? multipart upload? JSON bounding boxes?)?
- **Tunnel mechanism**: ngrok free tier, Colab's built-in port forwarding, or another option? How is the public URL passed to the Streamlit app at runtime?
- **Streamlit UI layout**: file uploader → detection display. What metadata is shown alongside the image (pattern name, confidence score, bounding box coords)?
- **Error handling**: what happens when the Colab session is down (tunnel unreachable)?
- **Deployment of the Streamlit app itself**: local only, or hosted (Streamlit Community Cloud)?
- **Pattern visualisation**: colour-coded boxes per pattern class? Legend? Confidence threshold slider?

**Blocks**: *(none — terminal ticket for the app spec)*

## Resolution

- **Colab API Backend**: FastAPI + `uvicorn` background server on Colab exposing `POST /predict` (multipart image upload + `conf_threshold`/`iou_threshold` params) returning JSON with `inference_time_ms`, `detections` array (`class_id`, `class_name`, `confidence`, `bbox`), and `annotated_image_base64`.
- **Tunneling**: `cloudflared` (Cloudflare Tunnel) as default (no account token needed) returning `https://*.trycloudflare.com` URL entered via Streamlit sidebar.
- **UI Layout & Interactive Controls**:
  - **Sidebar**: Connection badge, API URL input, Confidence slider (0.10–0.90, default 0.25), IoU NMS slider (0.10–0.90, default 0.45), and color-coded class legend.
  - **Main Area**: Drag-and-drop file uploader, side-by-side 2-column view (Original Chart vs Detection Overlay), Detection Summary Table with latency metrics.
- **Error Handling & Offline Demo Mode**: `GET /health` connectivity check; error banner when offline + toggleable **Offline Demo Mode** loading pre-computed detection samples from `samples/` for offline evaluation.
- **Deployment**: Free hosting on **Streamlit Community Cloud** (linked to GitHub repo) + local execution (`streamlit run app.py`).
