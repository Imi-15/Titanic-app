document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('predictionForm');
    const resultContainer = document.getElementById('resultContainer');

    form.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        // Show loading state
        const submitBtn = form.querySelector('.predict-btn');
        const originalText = submitBtn.textContent;
        submitBtn.textContent = '🔄 Predicting...';
        submitBtn.disabled = true;

        // Collect form data
        const formData = new FormData(form);
        const data = Object.fromEntries(formData.entries());
        
        // Convert numeric fields
        data.Pclass = parseInt(data.Pclass);
        data.Age = parseFloat(data.Age);
        data.SibSp = parseInt(data.SibSp);
        data.Parch = parseInt(data.Parch);
        data.Fare = parseFloat(data.Fare);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(data)
            });

            const result = await response.json();

            if (response.ok) {
                displayResult(result);
                resultContainer.style.display = 'flex';
                // Scroll to result
                resultContainer.scrollIntoView({ behavior: 'smooth', block: 'center' });
            } else {
                alert('❌ Error: ' + (result.error || 'Unknown error occurred'));
            }
        } catch (error) {
            console.error('Error:', error);
            alert('❌ An error occurred while making the prediction. Please try again.');
        } finally {
            submitBtn.textContent = originalText;
            submitBtn.disabled = false;
        }
    });
});

function displayResult(result) {
    const statusDiv = document.getElementById('survivalStatus');
    const confidenceDiv = document.getElementById('confidence');
    const survivedProb = document.getElementById('survivedProb');
    const notSurvivedProb = document.getElementById('notSurvivedProb');
    const survivedProbText = document.getElementById('survivedProbText');
    const notSurvivedProbText = document.getElementById('notSurvivedProbText');

    // Set survival status
    if (result.survival_prediction === 1) {
        statusDiv.textContent = '✅ Survived!';
        statusDiv.className = 'survival-status survived';
    } else {
        statusDiv.textContent = '❌ Not Survived';
        statusDiv.className = 'survival-status not-survived';
    }

    // Set confidence
    const confidencePercent = (result.confidence * 100).toFixed(1);
    confidenceDiv.textContent = `Confidence: ${confidencePercent}%`;

    // Set probability bars
    const survivedPercent = (result.probability_survived * 100).toFixed(1);
    const notSurvivedPercent = (result.probability_not_survived * 100).toFixed(1);
    
    survivedProb.style.width = survivedPercent + '%';
    survivedProbText.textContent = survivedPercent + '%';
    
    notSurvivedProb.style.width = notSurvivedPercent + '%';
    notSurvivedProbText.textContent = notSurvivedPercent + '%';
}

function resetForm() {
    document.getElementById('predictionForm').reset();
    document.getElementById('resultContainer').style.display = 'none';
    window.scrollTo({ top: 0, behavior: 'smooth' });
}
