document.addEventListener('DOMContentLoaded', function() {
  // ---------------- Smooth scroll for anchor links ----------------
  document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function(e) {
      e.preventDefault();
      const targ = document.querySelector(this.getAttribute('href'));
      if (targ) targ.scrollIntoView({ behavior: 'smooth' });
    });
  });

  // ---------------- Flash messages auto-hide & slide ----------------
  const flashMessages = document.querySelectorAll('.flash-message');
  flashMessages.forEach(msg => {
    // Start off-screen for slide-in effect
    msg.style.transform = 'translateX(100%)';
    msg.style.opacity = '0';
    setTimeout(() => {
      msg.style.transition = 'transform 0.5s ease, opacity 0.5s ease';
      msg.style.transform = 'translateX(0)';
      msg.style.opacity = '0.95';
    }, 50); // Slight delay to trigger transition

    // Auto-hide after 3 seconds
    setTimeout(() => {
      msg.style.transform = 'translateX(100%)';
      msg.style.opacity = '0';
      setTimeout(() => msg.remove(), 500); // Remove from DOM
    }, 3000);
  });
});
document.addEventListener('DOMContentLoaded', function() {
  const themeToggle = document.getElementById('theme-toggle');
  const body = document.body;

  // Load saved theme
  if (localStorage.getItem('theme') === 'dark') {
    body.classList.add('dark-mode');
    themeToggle.textContent = '☀️ Light Mode';
  }

  themeToggle.addEventListener('click', () => {
    body.classList.toggle('dark-mode');

    if (body.classList.contains('dark-mode')) {
      themeToggle.textContent = '☀️ Light Mode';
      localStorage.setItem('theme', 'dark');
    } else {
      themeToggle.textContent = '🌙 Dark Mode';
      localStorage.setItem('theme', 'light');
    }
  });
});
document.addEventListener("DOMContentLoaded", () => {
  const startBtn = document.getElementById("startQuiz");
  const instructions = document.getElementById("instructions");
  const quizContainer = document.getElementById("quizContainer");
  const quizImage = document.getElementById("quizImage");
  const optionsContainer = document.getElementById("optionsContainer");
  const backBtn = document.getElementById("backBtn");
  const nextBtn = document.getElementById("nextBtn");
  const resultContainer = document.getElementById("resultContainer");
  const scoreText = document.getElementById("scoreText");
  const severityText = document.getElementById("severityText");
  const totalQuestionsResult = document.getElementById("totalQuestionsResult");
  const restartQuiz = document.getElementById("restartQuiz");
  const attemptsTable = document.getElementById("attemptsTable");
  const currentQuestionEl = document.getElementById("currentQuestion");
  const totalQuestionsEl = document.getElementById("totalQuestions");

  let quizQuestions = [];
  let currentIndex = 0;
  let userAnswers = [];

  function shuffleArray(arr) {
    return arr.sort(() => Math.random() - 0.5);
  }

  function generateQuiz(data) {
    quizQuestions = shuffleArray(data).slice(0, 10);
    totalQuestionsEl.textContent = quizQuestions.length;
  }

  function loadQuestion(index) {
    currentIndex = index;
    const question = quizQuestions[index];
    currentQuestionEl.textContent = index + 1;

    quizImage.src = `/static/plates/${encodeURIComponent(question.filename)}`;

    // Ensure unique wrong options
    let wrongOptions = shuffleArray(
      [...new Set(quizQuestions.map(q => q.correct).filter(a => a !== question.correct))]
    ).slice(0, 3);

    let allOptions = shuffleArray([question.correct, ...wrongOptions]);

    optionsContainer.innerHTML = "";
    allOptions.forEach(option => {
      const btn = document.createElement("button");
      btn.className = "btn btn-outline-primary";
      btn.textContent = option;
      if (userAnswers[index] === option) {
        btn.classList.remove("btn-outline-primary");
        btn.classList.add("btn-primary");
      }
      btn.onclick = () => selectOption(option);
      optionsContainer.appendChild(btn);
    });

    nextBtn.disabled = !userAnswers[index];
    backBtn.disabled = index === 0;
  }

  function selectOption(selected) {
  userAnswers[currentIndex] = selected;

  Array.from(optionsContainer.children).forEach(btn => {
    btn.classList.remove("btn-primary");
    btn.classList.remove("btn-outline-primary");
    btn.classList.add("btn-outline-primary");

    if (btn.textContent === selected) {
      btn.classList.remove("btn-outline-primary");
      btn.classList.add("btn-primary");
    }
  });

  nextBtn.disabled = false;
}


  nextBtn.addEventListener("click", () => {
    if (!userAnswers[currentIndex]) return alert("Select an option first.");
    if (currentIndex < quizQuestions.length - 1) loadQuestion(currentIndex + 1);
    else showResult();
  });

  backBtn.addEventListener("click", () => {
    if (currentIndex > 0) loadQuestion(currentIndex - 1);
  });

  startBtn.addEventListener("click", () => {
    fetch("/static/models/data.json")
      .then(res => res.json())
      .then(data => {
        generateQuiz(data);
        instructions.classList.add("d-none");
        quizContainer.classList.remove("d-none");
        currentIndex = 0;
        userAnswers = [];
        loadQuestion(currentIndex);
      })
      .catch(err => console.error("Error loading quiz:", err));
  });

  function showResult() {
    quizContainer.classList.add("d-none");
    resultContainer.classList.remove("d-none");

    let score = 0;
    quizQuestions.forEach((q, idx) => {
      if (userAnswers[idx] === q.correct) score++;
    });

    scoreText.textContent = score;
    totalQuestionsResult.textContent = quizQuestions.length;

    severityText.textContent =
      score >= quizQuestions.length * 0.8
        ? "Normal"
        : score >= quizQuestions.length * 0.5
        ? "Mild Color Blindness"
        : "Severe Color Blindness";

    let pastScores = JSON.parse(localStorage.getItem("colorblind_scores") || "[]");
    pastScores.push({
      score: score,
      total: quizQuestions.length,
      severity: severityText.textContent,
      date: new Date().toLocaleString()
    });
    localStorage.setItem("colorblind_scores", JSON.stringify(pastScores));

    attemptsTable.innerHTML = pastScores
      .map(
        (attempt, i) => `
        <tr>
          <td>${i + 1}</td>
          <td>${attempt.score}/${attempt.total}</td>
          <td>${attempt.severity}</td>
          <td>${attempt.date}</td>
        </tr>`
      )
      .join("");
  }

  restartQuiz.addEventListener("click", () => {
    resultContainer.classList.add("d-none");
    instructions.classList.remove("d-none");
  });
});
