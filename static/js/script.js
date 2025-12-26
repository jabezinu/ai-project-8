document.getElementById('model_type').addEventListener('change', (e) => {
    const model = e.target.value;
    const metrics = MODEL_METRICS[model];
    document.getElementById('model-r2').innerText = metrics.r2;
    document.getElementById('model-mae').innerText = metrics.mae;
    document.getElementById('model-rmse').innerText = metrics.rmse;
});

document.getElementById('prediction-form').addEventListener('submit', async (e) => {
    e.preventDefault();

    const form = e.target;
    const btn = form.querySelector('button');
    const resultCard = document.getElementById('result-card');
    const resultValue = document.getElementById('result-value');

    // Show loading state
    const originalBtnText = btn.innerHTML;
    btn.innerHTML = '<span class="loading-spinner"></span>Predicting...';
    btn.disabled = true;

    const formData = {
        'model_type': document.getElementById('model_type').value,
        'CROP TYPE': document.getElementById('crop_type').value,
        'SOIL TYPE': document.getElementById('soil_type').value,
        'REGION': document.getElementById('region').value,
        'TEMPERATURE': document.getElementById('temperature').value,
        'WEATHER CONDITION': document.getElementById('weather').value
    };

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });

        const data = await response.json();

        if (data.success) {
            resultValue.innerText = data.prediction;
            document.getElementById('algo-used').innerText = `Algorithm: ${data.model_used}`;
            resultCard.style.display = 'block';
            resultCard.scrollIntoView({ behavior: 'smooth' });
        } else {
            alert('Error: ' + data.error);
        }
    } catch (error) {
        console.error('Fetch error:', error);
        alert('An error occurred while making the prediction.');
    } finally {
        btn.innerHTML = originalBtnText;
        btn.disabled = false;
    }
});
