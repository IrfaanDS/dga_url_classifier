async function checkDomain() {
    const input = document.getElementById('urlInput');
    const resultBox = document.getElementById('resultBox');
    const resultContainer = document.getElementById('resultContainer');
    const analyzeBtn = document.querySelector('button');

    const url = input.value.trim();
    if (!url) return;

    // Reset and Load
    analyzeBtn.disabled = true;
    analyzeBtn.innerText = "Analyzing...";
    resultContainer.classList.add('hidden');

    try {
        const response = await fetch('http://127.0.0.1:8000/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url: url })
        });

        const data = await response.json();

        // Update UI
        document.getElementById('label').innerText = data.is_dga ? "MALICIOUS DGA" : "SECURE DOMAIN";
        document.getElementById('confidence').innerText = (data.confidence * 100).toFixed(1);
        
        // Dynamic styling class
        resultBox.className = data.is_dga ? 'dga' : 'legit';
        resultContainer.classList.remove('hidden');

    } catch (e) {
        alert("Backend not reachable. Check your FastAPI terminal.");
    } finally {
        analyzeBtn.disabled = false;
        analyzeBtn.innerText = "Analyze";
    }
}