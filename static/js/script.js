
document.addEventListener("DOMContentLoaded", function () {

    // Tombol prediksi
    const predictionForm = document.querySelector("#predictionForm");

    if (predictionForm) {
        predictionForm.addEventListener("submit", function () {

            const submitButton = predictionForm.querySelector(
                'button[type="submit"]'
            );

            if (submitButton) {
                submitButton.disabled = true;
                submitButton.innerHTML =
                    '<i class="fas fa-spinner fa-spin"></i> Memproses Prediksi...';
            }
        });
    }

});
