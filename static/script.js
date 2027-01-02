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
    const canFormat = typeof marked !== "undefined" && typeof DOMPurify !== "undefined";

    // The section being read, so that text arriving above it does not move it.
    const reading = [...resultBox.querySelectorAll("h2[id]")]
        .filter(heading => !firstLook && heading.getBoundingClientRect().top < 200)
        .pop();
    const readingTop = reading && reading.getBoundingClientRect().top;

    // The answer includes text from web searches, so clean it before showing it.
    if (canFormat) {
        resultBox.innerHTML = DOMPurify.sanitize(marked.parse(markdown));
        layoutPlan(resultBox);
    } else {
        resultBox.innerText = markdown;
    }

    document.getElementById("planNav").classList.toggle("hidden", !canFormat);
    document.getElementById("threadInfo").textContent = info;
    resultSection.classList.remove("hidden");

    // Scroll only when the plan appears, not under someone already reading it.
    if (firstLook) {
        resultSection.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });
    } else if (reading && document.getElementById(reading.id)) {
        window.scrollBy(0, document.getElementById(reading.id).getBoundingClientRect().top - readingTop);
    }
}

const SECTIONS = [
    ["flight_results", "Travel Information"],
    ["hotel_results", "Hotel Suggestions"],
    ["weather_results", "Weather Information"],
    ["itinerary", "Day-by-Day Itinerary"]
];

// A live hotel line after its name: ", Tokyo: INR 1,896 per night, rated 4.3"
const LIVE_HOTEL = /^(?:, (.+?))?: (.+? per night)(?:, (rated [\d.]+))?$/;

// Put the itinerary first, hotels in cards and the forecast in a grid.
// Anything in an unexpected format stays as it was written.
function layoutPlan(box) {
    const headings = {};

    for (const [key, title] of SECTIONS) {
        const heading = [...box.querySelectorAll("h2")].find(h2 => h2.textContent.trim() === title);

        if (heading) {
            heading.id = key;
            headings[key] = heading;
        }
    }

    const nodes = [...box.children];
    const from = key => headings[key] ? nodes.indexOf(headings[key]) : nodes.length;

    nodes.slice(from("hotel_results"), from("weather_results"))
        .filter(node => node.tagName === "UL")
        .forEach(hotelCards);

    nodes.filter(node => node.tagName === "H3" && node.textContent.includes("Upcoming Forecast"))
        .forEach(forecastGrid);

    // The itinerary is the last section; the closing note stays at the end.
    if (headings.itinerary && headings.flight_results) {
        const itinerary = nodes.slice(from("itinerary"));

        if (itinerary.at(-1).textContent.startsWith("Note:")) {
            itinerary.pop();
        }

        headings.flight_results.before(...itinerary);
    }
}

function hotelCards(list) {
    list.className = "hotel-list";
    list.setAttribute("role", "list"); // Safari drops it when bullets are hidden

    for (const item of list.children) {
        const line = item.querySelector(":scope > p:only-child") || item;
        const name = line.firstElementChild;

        if (line.children.length !== 1 || name.tagName !== "STRONG" || line.firstChild !== name) {
            continue;
        }

        const rest = line.textContent.slice(name.textContent.length).trim();
        const live = rest.match(LIVE_HOTEL);
        const fields = live ? live.slice(1) : rest.split(/(?:^|\s)[\u2013\u2014-]\s|;\s/);

        item.replaceChildren(name, ...fields.filter(Boolean).map(text => {
            const field = document.createElement("span");
            field.textContent = text.trim();
            field.className = /(?:\/|per)\s*night/i.test(text) ? "hotel-price" : "";
            return field;
        }));
    }
}

function forecastGrid(heading) {
    const grid = document.createElement("div");
    grid.className = "forecast";

    while (/^Day \d/.test(heading.nextElementSibling?.firstElementChild?.textContent)) {
        const day = heading.nextElementSibling;

        const label = day.firstElementChild;
        label.textContent = label.textContent.replace(/ \u2014 (\d{4}-\d\d-\d\d) at /, (_, date) =>
            `: ${new Date(`${date}T00:00`).toLocaleDateString("en-GB", { day: "numeric", month: "short" })}, `);

        // The same icons on every day only add clutter.
        day.childNodes.forEach(node => {
            if (node.nodeType === Node.TEXT_NODE) {
                node.data = node.data.replace(/\u{1F321}\uFE0F? *|\u{1F4A1} */gu, "").replace(/\| *\u2601\uFE0F?/u, "|");
            }
        });
        grid.append(day);
    }

    if (grid.children.length) {
        heading.after(grid);
    }
}

// The plan so far, shown while the rest is still being written.
function draftPlan(parts) {
    return SECTIONS
        .map(([key, title]) => `## ${title}\n\n${parts[key] || "*Working on it...*"}`)
        .join("\n\n");
}

// The server sends one JSON object per line: each section, then the whole plan.
async function readPlan(response, onSection) {
    if (!response.ok) {
        if (response.status === 403) { // not this browser's trip, so start a new one
            currentThreadId = null;
            localStorage.removeItem("travel_thread_id");
        }
        return response.json().catch(() => ({})); // the host's own error pages are not JSON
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
        // The browser's own errors, such as "Failed to fetch", mean little to a visitor.
        showError(error.name === "Error" ? error.message : "The connection was lost. Please try again.");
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
    const PDF_WIDTH_PX = 697; // A4 width at 96 dpi, less the side margins: wider is cut off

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
            avoid: ["tr", "h1", "h2", "h3", ".hotel-list", ".forecast", "li"]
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