document.addEventListener('DOMContentLoaded', () => {
  const video = document.getElementById('video');
  const canvas = document.getElementById('canvas');
  const resultDiv = document.getElementById('result');

  function startCamera() {
    navigator.mediaDevices.getUserMedia({ video: true })
      .then(stream => {
        video.style.display = 'block';
        video.srcObject = stream;
      })
      .catch(err => {
        alert("Camera access denied!");
        console.error(err);
      });
  }

  function capturePhoto() {
    const context = canvas.getContext('2d');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    const dataUrl = canvas.toDataURL('image/jpeg');

    fetch('/predict', {
      method: 'POST',
      body: JSON.stringify({ image: dataUrl }),
      headers: { 'Content-Type': 'application/json' }
    })
      .then(response => response.json())
      .then(data => {
        if (data.error) {
          resultDiv.textContent = "Prediction failed!";
        } else {
          resultDiv.innerHTML = `
            Age Range: <span style="color: #00f0ff;">${data.age_range}</span>
          `;

        }
      })
      .catch(err => {
        resultDiv.textContent = "Prediction failed!";
        console.error(err);
      });
  }

  // Expose the functions globally so HTML buttons can call them
  window.startCamera = startCamera;
  window.capturePhoto = capturePhoto;
});
