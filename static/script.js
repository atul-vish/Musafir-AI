let currentThreadId = localStorage.getItem("travel_thread_id") || null;
let latestAnswerMarkdown = "";

function setPrompt(text) {
    document.getElementById("userInput").value = text;
}

function newTrip() {
    currentThreadId = null;
    latestAnswerMarkdown = "";
    toggleReport(false);
    localStorage.removeItem("travel_thread_id");
    document.getElementById("userInput").value = "";
    document.getElementById("resultSection").classList.add("hidden");
    hideError();
    document.getElementById("userInput").focus();
}

function toggleReport(open) {
    const box = document.getElementById("reportBox");
    const show = open ?? box.classList.contains("hidden");

    box.classList.toggle("hidden", !show);
    document.querySelector(".report-btn").setAttribute("aria-expanded", show);
    document.getElementById("reportStatus").textContent = "";
}

async function sendReport() {
    const input = document.getElementById("reportInput");
    const status = document.getElementById("reportStatus");
    const note = input.value.trim();

    if (note.length < 3) {
        status.textContent = "Please describe the problem.";
        return;
    }

    const button = document.getElementById("reportSend");
    button.disabled = true;

    try {
        const response = await fetch("/api/report", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ thread_id: currentThreadId, note: note })
        });

        if (!response.ok) {
            throw new Error();
        }

        input.value = "";
        status.textContent = "Thank you. We will check it.";
    } catch {
        status.textContent = "The report could not be sent. Please try again later.";
    } finally {
        button.disabled = false;
    }
}

function setLoading(isLoading) {
    const sendBtn = document.getElementById("sendBtn");
    const btnText = document.getElementById("btnText");
    const btnLoader = document.getElementById("btnLoader");

    sendBtn.disabled = isLoading;
    document.querySelectorAll(".copy-btn").forEach(button => button.disabled = isLoading);
    if (isLoading) {
        toggleReport(false);
    }
    document.querySelector(".download-btn").disabled = isLoading;
    // A reply still on its way would bring the old conversation back.
    document.getElementById("newTripBtn").disabled = isLoading;

    if (isLoading) {
        btnText.classList.add("hidden");
        btnLoader.classList.remove("hidden");
    } else {
        btnText.classList.remove("hidden");
        btnLoader.classList.add("hidden");
    }
}

function showError(message) {
    const errorBox = document.getElementById("errorBox");

    errorBox.textContent = message;
    errorBox.classList.remove("hidden");
}

function hideError() {
    const errorBox = document.getElementById("errorBox");

    errorBox.classList.add("hidden");
    errorBox.textContent = "";
}

function renderPlan(markdown, info) {
    const resultSection = document.getElementById("resultSection");
    const resultBox = document.getElementById("resultBox");
    const firstLook = resultSection.classList.contains("hidden");

    // The answer includes text from web searches, so clean it before showing it.
    if (typeof marked !== "undefined" && typeof DOMPurify !== "undefined") {
        resultBox.innerHTML = DOMPurify.sanitize(marked.parse(markdown));
    } else {
        resultBox.innerText = markdown;
    }

    document.getElementById("threadInfo").textContent = info;
    resultSection.classList.remove("hidden");

    // Scroll only when the plan appears, not under someone already reading it.
    if (firstLook) {
        resultSection.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });
    }
}

const SECTIONS = [
    ["flight_results", "Travel Information"],
    ["hotel_results", "Hotel Suggestions"],
    ["weather_results", "Weather Information"],
    ["itinerary", "Day-by-Day Itinerary"]
];

// The plan so far, shown while the rest is still being written.
function draftPlan(parts) {
    return SECTIONS
        .map(([key, title]) => `## ${title}\n\n${parts[key] || "*Working on it...*"}`)
        .join("\n\n");
}

// The server sends one JSON object per line: each section, then the whole plan.
async function readPlan(response, onSection) {
    if (!response.ok) {
        return response.json();
    }

    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";

    while (true) {
        const { value, done } = await reader.read();

        if (done) {
            throw new Error("The connection was lost before the plan was finished.");
        }

        const lines = (buffer + value).split("\n");
        buffer = lines.pop();

        for (const line of lines) {
            const data = JSON.parse(line);

            if ("success" in data) {
                return data;
            }

            onSection(data.section, data.text);
        }
    }
}

async function sendMessage() {
    hideError();

    const input = document.getElementById("userInput");
    const message = input.value.trim();

    if (!message) {
        showError("Please enter your travel request first.");
        return;
    }

    setLoading(true);
    document.getElementById("resultSection").classList.add("hidden");
    const parts = {};

    try {
        const response = await fetch("/api/travel", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                message: message,
                thread_id: currentThreadId
            })
        });

        const data = await readPlan(response, (section, text) => {
            parts[section] = text;
            renderPlan(draftPlan(parts), "Writing your plan...");
        });

        if (!data.success) {
            throw new Error(data.error || "Something went wrong.");
        }

        currentThreadId = data.thread_id;
        localStorage.setItem("travel_thread_id", currentThreadId);

        latestAnswerMarkdown = data.answer;
        renderPlan(data.answer, `Thread ID: ${data.thread_id}`);

    } catch (error) {
        showError(error.message);
        // Put the previous plan back in place of a half-written one.
        if (latestAnswerMarkdown) {
            renderPlan(latestAnswerMarkdown, `Thread ID: ${currentThreadId}`);
        } else {
            document.getElementById("resultSection").classList.add("hidden");
        }
        // Last, so that bringing the old plan back does not scroll past it.
        document.getElementById("errorBox").scrollIntoView({ behavior: "smooth", block: "center" });
    } finally {
        setLoading(false);
    }
}

function copyResult() {
    const resultBox = document.getElementById("resultBox");
    const text = resultBox.innerText;

    if (!text) {
        return;
    }

    navigator.clipboard.writeText(text)
        .then(() => {
            const copyBtn = document.querySelector(".copy-btn:not(.report-btn)");
            const oldText = copyBtn.textContent;

            copyBtn.textContent = "Copied!";

            setTimeout(() => {
                copyBtn.textContent = oldText;
            }, 1400);
        })
        .catch(() => {
            showError("Could not copy result.");
        });
}

function downloadPDF() {
    const pdfContent = document.getElementById("pdfContent");

    if (!latestAnswerMarkdown || !pdfContent) {
        showError("No travel plan available to download.");
        return;
    }

    const downloadBtn = document.querySelector(".download-btn");
    const oldText = downloadBtn.textContent;

    downloadBtn.textContent = "Preparing PDF...";
    downloadBtn.disabled = true;

    // Render a clean copy of the plan in an off-screen, fixed-width sandbox.
    // Capturing the live element makes html2canvas include the page's scroll
    // offset and the hero/card layout above it, which shows up as a large
    // blank band at the top of the PDF.
    const PDF_WIDTH_PX = 794; // A4 width at 96 dpi

    const sandbox = document.createElement("div");
    sandbox.style.cssText = [
        "position: fixed",
        "top: 0",
        "left: 0",
        `width: ${PDF_WIDTH_PX}px`,
        "z-index: -1",
        "background: #ffffff",
        "pointer-events: none"
    ].join(";");

    const clone = pdfContent.cloneNode(true);
    clone.removeAttribute("id");
    clone.style.cssText = [
        "margin: 0",
        "padding: 0",
        "border: none",
        "box-shadow: none",
        `width: ${PDF_WIDTH_PX}px`,
        "background: #ffffff"
    ].join(";");

    // Show the title that is hidden on screen, and drop anything that is UI-only.
    const pdfTitle = clone.querySelector(".pdf-title");
    if (pdfTitle) {
        pdfTitle.style.display = "block";
        pdfTitle.style.marginTop = "0";
    }
    clone.querySelectorAll(".result-actions, #threadInfo").forEach(el => el.remove());

    // Make sure nothing at the top of the document adds spacing.
    const firstChild = clone.firstElementChild;
    if (firstChild) {
        firstChild.style.marginTop = "0";
        firstChild.style.paddingTop = "0";
    }

    sandbox.appendChild(clone);
    document.body.appendChild(sandbox);

    const options = {
        margin: [0.5, 0.5, 0.6, 0.5], // top, left, bottom, right (inches)
        filename: "ai-travel-plan.pdf",
        image: {
            type: "jpeg",
            quality: 0.98
        },
        html2canvas: {
            scale: 2,
            useCORS: true,
            backgroundColor: "#ffffff",
            scrollX: 0,
            scrollY: 0,
            x: 0,
            y: 0,
            windowWidth: PDF_WIDTH_PX
        },
        jsPDF: {
            unit: "in",
            format: "a4",
            orientation: "portrait"
        },
        // "avoid-all" pushed every table/list to the next page and left big
        // empty gaps. Only keep rows and headings from splitting instead.
        pagebreak: {
            mode: ["css", "legacy"],
            avoid: ["tr", "h1", "h2", "h3", "li"]
        }
    };

    const cleanup = () => {
        sandbox.remove();
        downloadBtn.textContent = oldText;
        downloadBtn.disabled = false;
    };

    html2pdf()
        .set(options)
        .from(clone)
        .save()
        .then(cleanup)
        .catch(() => {
            cleanup();
            showError("Could not download PDF.");
        });
}

document.addEventListener("keydown", function(event) {
    if (event.ctrlKey && event.key === "Enter") {
        sendMessage();
    }
});