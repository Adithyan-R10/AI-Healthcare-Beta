
import base64
import requests

# Change this to the path of your test image.
image_path = r"C:\Users\dell\Desktop\AI Healthcare data\CNN\Test\test_patient_SOB_M_MC-14-18842_malignant_SOB_M_MC-14-18842-40-010.png"

url = "http://127.0.0.1:8000/predict-image"

with open(image_path, "rb") as image_file:
    response = requests.post(
        url,
        files={"file": (image_path.split("\\")[-1], image_file)}
    )

print("HTTP status:", response.status_code)

if response.status_code == 200:
    result = response.json()

    print("Prediction:", result["prediction"])
    print("Benign score:", result["probability_of_benign"])
    print("Malignant score:", result["probability_of_malignant"])

    # Decode the Grad-CAM PNG and save it.
    image_data = base64.b64decode(result["gradcam_overlay_base64"])

    output_path = "gradcam_overlay.png"

    with open(output_path, "wb") as output_file:
        output_file.write(image_data)

    print("Grad-CAM image saved to:", output_path)
else:
    print(response.text)
