// DOM Elements
const uploadForm = document.getElementById('upload-form');
const loadingOverlay = document.getElementById('loading-overlay');
const resultsSection = document.getElementById('results-section');
const predictionsGrid = document.getElementById('predictions-grid');
const primaryPrediction = document.getElementById('primary-prediction');
const confidenceFill = document.getElementById('confidence-fill');
const confidenceValue = document.getElementById('confidence-value');
const uncertaintyValue = document.getElementById('uncertainty-value');
const segmentationImg = document.getElementById('segmentation-img');
const heatmapImg = document.getElementById('heatmap-img');
const featuresImg = document.getElementById('features-img');
const comparisonImg = document.getElementById('comparison-img');

// Status elements for visualizations
const segmentationStatus = document.getElementById('segmentation-status');
const heatmapStatus = document.getElementById('heatmap-status');
const featuresStatus = document.getElementById('features-status');
const comparisonStatus = document.getElementById('comparison-status');

// Tab functionality
const tabBtns = document.querySelectorAll('.tab-btn');
const tabPanes = document.querySelectorAll('.tab-pane');

// Navigation functionality
const navLinks = document.querySelectorAll('.nav a');
const pages = document.querySelectorAll('.page');

// Current prediction ID
let currentPredictionId = null;

// Page navigation
navLinks.forEach(link => {
    link.addEventListener('click', (e) => {
        e.preventDefault();
        const pageId = link.getAttribute('data-page');
        
        // Update active nav link
        navLinks.forEach(l => l.classList.remove('active'));
        link.classList.add('active');
        
        // Show selected page
        pages.forEach(page => {
            page.classList.add('hidden');
            page.classList.remove('active');
        });
        
        const targetPage = document.getElementById(`${pageId}-page`);
        if (targetPage) {
            targetPage.classList.remove('hidden');
            targetPage.classList.add('active');
            
            // If history page, load history data
            if (pageId === 'history') {
                loadHistoryData();
            }
        }
    });
});

// Tab switching
tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        const tabId = btn.getAttribute('data-tab');
        
        // Update active tab button
        tabBtns.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        
        // Show selected tab pane
        tabPanes.forEach(pane => {
            pane.classList.remove('active');
        });
        
        const targetPane = document.getElementById(`${tabId}-tab`);
        if (targetPane) {
            targetPane.classList.add('active');
        }
    });
});

// Form submission
uploadForm.addEventListener('submit', function(e) {
    e.preventDefault();
    
    const formData = new FormData(this);
    
    // Show loading overlay
    loadingOverlay.classList.remove('hidden');
    
    // Send request to server
    fetch('/predict', {
        method: 'POST',
        body: formData
    })
    .then(response => {
        if (!response.ok) {
            return response.json().then(data => {
                throw new Error(data.error || `HTTP error! status: ${response.status}`);
            });
        }
        return response.json();
    })
    .then(data => {
        // Hide loading overlay
        loadingOverlay.classList.add('hidden');
        
        // Store prediction ID
        currentPredictionId = data.prediction_id;
        
        // Save to localStorage for history (only essential data to avoid quota issues)
        saveToHistory(data);
        
        // Show results section
        resultsSection.classList.remove('hidden');
        
        // Update primary prediction with intelligent decision explanation
        // Prioritize VGG model as the primary classifier
        if (data.vgg_classifier && data.vgg_classifier.label) {
            const label = data.vgg_classifier.label;
            const prob = data.vgg_classifier.prob;
            
            // Map new class names to UI-friendly labels
            let displayLabel = label;
            let labelClass = '';
            
            if (label === 'Normal') {
                displayLabel = 'Normal';
                labelClass = 'no-stroke';
            } else if (label === 'Hemorrhagic Stroke') {
                displayLabel = 'Hemorrhagic Stroke';
                labelClass = 'stroke';
            } else if (label === 'Ischemic Stroke') {
                displayLabel = 'Ischemic Stroke';
                labelClass = 'stroke';
            } else if (label === 'Chronic Ischemic') {
                displayLabel = 'Chronic Ischemic';
                labelClass = 'stroke';
            } else if (label === 'Other Abnormal Findings') {
                displayLabel = 'Other Abnormal Findings';
                labelClass = 'unknown-findings';
            } else if (label.includes('stroke')) {
                displayLabel = 'Stroke Detected';
                labelClass = 'stroke';
            } else {
                displayLabel = 'No Stroke Detected';
                labelClass = 'no-stroke';
            }
            
            primaryPrediction.innerHTML = `
                <span class="prediction-label ${labelClass}">
                    ${displayLabel}
                </span>
                <span class="prediction-prob">${Math.round(prob * 100)}%</span>
            `;
            
            // Update confidence meter
            confidenceFill.style.width = `${prob * 100}%`;
            confidenceValue.textContent = `${Math.round(prob * 100)}%`;
        }
        
        // Update uncertainty
        if (data.uncertainty && data.uncertainty.std !== undefined) {
            uncertaintyValue.innerHTML = `<span>± ${Math.round(data.uncertainty.std * 100)}%</span>`;
        }
        
        // Update model predictions
        updatePredictions(data);
        
        // Update visualizations
        updateVisualizations(data);
        
        // Add report generation buttons
        addReportButtons();
        
        // Scroll to results
        resultsSection.scrollIntoView({ behavior: 'smooth' });
    })
    .catch(error => {
        console.error('Error:', error);
        loadingOverlay.classList.add('hidden');
        alert(`Error analyzing CT scan: ${error.message}`);
    });
});

// Save prediction to localStorage for history
function saveToHistory(data) {
    // Get existing history or initialize empty array
    let history = JSON.parse(localStorage.getItem('predictionHistory')) || [];
    
    // Create a minimal history item without large visualization data
    const historyItem = {
        prediction_id: data.prediction_id,
        timestamp: new Date().toISOString(),
        id: data.prediction_id,
        vgg_classifier: data.vgg_classifier,
        metadata: data.metadata
    };
    
    // Add to beginning of array
    history.unshift(historyItem);
    
    // Keep only the last 20 items to avoid localStorage quota issues
    if (history.length > 20) {
        history = history.slice(0, 20);
    }
    
    // Save back to localStorage
    try {
        localStorage.setItem('predictionHistory', JSON.stringify(history));
    } catch (e) {
        console.warn('Could not save to localStorage:', e);
    }
}

// Load history data from localStorage
function loadHistoryData() {
    const history = JSON.parse(localStorage.getItem('predictionHistory')) || [];
    const tbody = document.querySelector('.history-table tbody');
    
    // Clear existing rows
    tbody.innerHTML = '';
    
    if (history.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5" style="text-align: center;">No history data available</td></tr>';
        return;
    }
    
    // Add rows for each history item
    history.forEach(item => {
        const date = new Date(item.timestamp);
        const formattedDate = date.toLocaleString();
        const patientId = `PAT-${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}${String(date.getDate()).padStart(2, '0')}-${String(history.indexOf(item) + 1).padStart(3, '0')}`;
        const diagnosis = item.vgg_classifier?.label || item.fusion_model?.label || 'Unknown';
        const confidence = item.vgg_classifier?.prob ? Math.round(item.vgg_classifier.prob * 100) : 
                          (item.fusion_model?.prob ? Math.round(item.fusion_model.prob * 100) : 0);
        
        // Map new class names to UI-friendly labels
        let statusClass = '';
        let displayText = diagnosis;
        
        if (diagnosis === 'Normal') {
            statusClass = 'no-stroke';
            displayText = 'Normal';
        } else if (diagnosis === 'Hemorrhagic Stroke') {
            statusClass = 'stroke';
            displayText = 'Hemorrhagic Stroke';
        } else if (diagnosis === 'Ischemic Stroke') {
            statusClass = 'stroke';
            displayText = 'Ischemic Stroke';
        } else if (diagnosis === 'Chronic Ischemic') {
            statusClass = 'stroke';
            displayText = 'Chronic Ischemic';
        } else if (diagnosis === 'Other Abnormal Findings') {
            statusClass = 'unknown';
            displayText = 'Other Abnormal Findings';
        } else if (diagnosis.includes('stroke')) {
            statusClass = 'stroke';
            displayText = 'Stroke Detected';
        } else {
            statusClass = 'no-stroke';
            displayText = 'No Stroke';
        }
        
        const row = document.createElement('tr');
        row.innerHTML = `
            <td>${formattedDate}</td>
            <td>${patientId}</td>
            <td><span class="status ${statusClass}">${displayText}</span></td>
            <td>${confidence}%</td>
            <td><button class="btn-small view-report" data-id="${item.id}"><i class="fas fa-file-medical"></i> View Report</button></td>
        `;
        
        tbody.appendChild(row);
    });
    
    // Add event listeners to view report buttons
    document.querySelectorAll('.view-report').forEach(button => {
        button.addEventListener('click', function() {
            const predictionId = this.getAttribute('data-id');
            // Load the HTML report in a modal
            loadReportModal(predictionId);
        });
    });
}

// Add report generation buttons
function addReportButtons() {
    // Remove existing buttons if any
    const existingButtons = document.querySelector('.report-buttons');
    if (existingButtons) {
        existingButtons.remove();
    }
    
    // Create report buttons container
    const reportButtons = document.createElement('div');
    reportButtons.className = 'report-buttons';
    reportButtons.innerHTML = `
        <div class="section-header">
            <h3><i class="fas fa-file-export"></i> Export Report</h3>
            <p>Generate and download detailed analysis reports</p>
        </div>
        <div class="button-group">
            <button id="generate-pdf" class="btn-secondary">
                <i class="fas fa-file-pdf"></i> Generate PDF Report
            </button>
            <button id="export-html" class="btn-secondary">
                <i class="fas fa-file-code"></i> Export HTML Report
            </button>
            <button id="view-online" class="btn-secondary">
                <i class="fas fa-eye"></i> View Report Online
            </button>
        </div>
    `;
    
    // Insert before the visualizations section
    const visualizationsSection = document.querySelector('.visualizations');
    visualizationsSection.parentNode.insertBefore(reportButtons, visualizationsSection);
    
    // Add event listeners
    document.getElementById('generate-pdf').addEventListener('click', generatePDFReport);
    document.getElementById('export-html').addEventListener('click', exportHTMLReport);
    document.getElementById('view-online').addEventListener('click', viewReportOnline);
}

// Generate PDF report
function generatePDFReport() {
    if (!currentPredictionId) {
        alert('No prediction available for report generation');
        return;
    }
    
    // Show loading indicator
    const pdfButton = document.getElementById('generate-pdf');
    const originalText = pdfButton.innerHTML;
    pdfButton.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Generating PDF...';
    pdfButton.disabled = true;
    
    // Generate report (HTML->PDF conversion endpoint)
    window.open(`/export_pdf/${currentPredictionId}`, '_blank');
    
    // Restore button after a delay
    setTimeout(() => {
        pdfButton.innerHTML = originalText;
        pdfButton.disabled = false;
    }, 2000);
}

// Export HTML report
function exportHTMLReport() {
    if (!currentPredictionId) {
        alert('No prediction available for report generation');
        return;
    }
    
    // Show loading indicator
    const htmlButton = document.getElementById('export-html');
    const originalText = htmlButton.innerHTML;
    htmlButton.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Exporting HTML...';
    htmlButton.disabled = true;
    
    // Export report
    window.open(`/export_html/${currentPredictionId}`, '_blank');
    
    // Restore button after a delay
    setTimeout(() => {
        htmlButton.innerHTML = originalText;
        htmlButton.disabled = false;
    }, 2000);
}

// View report online
function viewReportOnline() {
    if (!currentPredictionId) {
        alert('No prediction available for report generation');
        return;
    }
    
    // Show loading indicator
    const viewButton = document.getElementById('view-online');
    const originalText = viewButton.innerHTML;
    viewButton.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Loading Report...';
    viewButton.disabled = true;
    
    // Fetch and display HTML report in a modal
    fetch(`/export_html/${currentPredictionId}`)
        .then(response => response.text())
        .then(htmlContent => {
            // Create modal to display report
            createReportModal(htmlContent);
        })
        .catch(error => {
            console.error('Error fetching report:', error);
            alert('Error loading report. Please try again.');
        })
        .finally(() => {
            // Restore button
            viewButton.innerHTML = originalText;
            viewButton.disabled = false;
        });
}

// Load and display report modal from history
function loadReportModal(predictionId) {
    // Set the current prediction ID for export buttons
    currentPredictionId = predictionId;
    
    // Show loading indicator
    const btn = event ? event.target.closest('button') : null;
    if (btn) {
        const originalText = btn.innerHTML;
        btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Loading...';
        btn.disabled = true;
    }
    
    // Fetch the HTML report for this prediction ID
    fetch(`/export_html/${predictionId}`)
        .then(response => {
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            return response.text();
        })
        .then(htmlContent => {
            createReportModal(htmlContent);
        })
        .catch(error => {
            console.error('Error loading report:', error);
            alert(`Error loading report for prediction ${predictionId.substring(0, 8)}: ${error.message}`);
        })
        .finally(() => {
            if (btn) {
                btn.disabled = false;
            }
        });
}

// Create modal to display report
function createReportModal(htmlContent) {
    // Remove existing modal if any
    const existingModal = document.getElementById('report-modal');
    if (existingModal) {
        existingModal.remove();
    }
    
    // Create modal
    const modal = document.createElement('div');
    modal.id = 'report-modal';
    modal.className = 'modal';
    modal.innerHTML = `
        <div class="modal-content">
            <div class="modal-header">
                <h2>Brain Stroke Detection Report</h2>
                <div class="modal-actions">
                    <button id="modal-export-pdf" class="btn-small">
                        <i class="fas fa-file-pdf"></i> Export PDF
                    </button>
                    <button id="modal-export-html" class="btn-small">
                        <i class="fas fa-file-code"></i> Export HTML
                    </button>
                    <button id="modal-close" class="btn-small">
                        <i class="fas fa-times"></i> Close
                    </button>
                </div>
            </div>
            <div class="modal-body">
                <iframe id="report-frame" srcdoc="${htmlContent.replace(/"/g, '&quot;')}"></iframe>
            </div>
        </div>
    `;
    
    // Add to document
    document.body.appendChild(modal);
    
    // Add event listeners
    document.getElementById('modal-close').addEventListener('click', () => {
        modal.remove();
    });
    
    document.getElementById('modal-export-pdf').addEventListener('click', () => {
        window.open(`/export_pdf/${currentPredictionId}`, '_blank');
    });
    
    document.getElementById('modal-export-html').addEventListener('click', () => {
        window.open(`/export_html/${currentPredictionId}`, '_blank');
    });
    
    // Close modal when clicking outside
    modal.addEventListener('click', (e) => {
        if (e.target === modal) {
            modal.remove();
        }
    });
    
    // Show modal
    modal.style.display = 'block';
}

// Update model predictions display
function updatePredictions(data) {
    predictionsGrid.innerHTML = '';
    
    // Define model display names and descriptions
    const modelInfo = {
        'vgg_classifier': {
            name: 'VGG19 Classifier',
            description: 'Classifies stroke types using transfer learning. Provides detailed stroke categorization.',
            purpose: 'Identifies specific stroke types and subcategories based on learned medical imaging patterns.'
        }
    };
    
    // Determine which model's prediction is being used as the final decision
    // Prioritize VGG classifier as the primary decision model
    let finalDecisionModel = 'vgg_classifier';
    
    // Create prediction items for each model
    Object.keys(modelInfo).forEach(modelKey => {
        if (data[modelKey]) {
            const modelData = data[modelKey];
            const info = modelInfo[modelKey];
                    
            // Extract label and probability
            let label = modelData.label || 'Unknown';
            let prob = modelData.prob !== undefined ? modelData.prob : 
                      (modelData.details && modelData.details.raw ? 
                       Math.max(...modelData.details.raw) : 0);
                    
            // Create model item
            const modelItem = document.createElement('div');
            modelItem.className = 'model-item';
            modelItem.innerHTML = `
                <div class="model-header">
                    <h3>${info.name}</h3>
                    <span class="model-purpose">${info.purpose}</span>
                </div>
                <div class="model-content">
                    <div class="prediction-result">
                        <span class="label">${label}</span>
                        <span class="probability">${Math.round(prob * 100)}%</span>
                    </div>
                    <p class="model-description">${info.description}</p>
                </div>
            `;
            
            predictionsGrid.appendChild(modelItem);
        }
    });
    
    // If no predictions available
    if (predictionsGrid.children.length === 0) {
        predictionsGrid.innerHTML = '<div class="no-predictions">No model predictions available</div>';
    }
}

// Update visualizations
function updateVisualizations(data) {
    // Reset all status messages
    segmentationStatus.textContent = 'Visualization not available';
    heatmapStatus.textContent = 'Visualization not available';
    featuresStatus.textContent = 'Visualization not available';
    comparisonStatus.textContent = 'Visualization not available';
    
    segmentationStatus.style.display = 'block';
    heatmapStatus.style.display = 'block';
    featuresStatus.style.display = 'block';
    comparisonStatus.style.display = 'block';
    
    // Update segmentation visualization
    if (data.visualizations && data.visualizations.segmentation) {
        segmentationImg.src = `data:image/png;base64,${data.visualizations.segmentation}`;
        segmentationStatus.style.display = 'none';
    }
    
    // Update heatmap visualization
    if (data.visualizations && data.visualizations.heatmap) {
        heatmapImg.src = `data:image/png;base64,${data.visualizations.heatmap}`;
        heatmapStatus.style.display = 'none';
    }
    
    // Update features visualization
    if (data.visualizations && data.visualizations.features) {
        featuresImg.src = `data:image/png;base64,${data.visualizations.features}`;
        featuresStatus.style.display = 'none';
    }
    
    // Update comparison visualization
    if (data.visualizations && data.visualizations.comparison) {
        comparisonImg.src = `data:image/png;base64,${data.visualizations.comparison}`;
        comparisonStatus.style.display = 'none';
    }
}

// File input change event
const fileInput = document.getElementById('ct-scan');
const fileLabel = document.querySelector('.file-upload-label');

fileInput.addEventListener('change', function() {
    if (this.files && this.files[0]) {
        const fileName = this.files[0].name;
        fileLabel.innerHTML = `
            <div class="upload-icon">
                <i class="fas fa-file-medical"></i>
            </div>
            <div class="upload-text">
                <span>${fileName}</span>
                <small>Ready for analysis</small>
            </div>
        `;
    }
});

// Settings page interactions
document.addEventListener('DOMContentLoaded', function() {
    // Threshold slider
    const thresholdSlider = document.getElementById('confidence-threshold');
    const thresholdValue = document.getElementById('threshold-value');
    
    if (thresholdSlider && thresholdValue) {
        thresholdSlider.addEventListener('input', function() {
            thresholdValue.textContent = `${this.value}%`;
        });
    }
    
    // Profile form submission
    const profileForm = document.querySelector('.profile-form');
    if (profileForm) {
        profileForm.addEventListener('submit', function(e) {
            e.preventDefault();
            // Add animation effect
            const submitBtn = this.querySelector('.btn-primary');
            const originalText = submitBtn.innerHTML;
            submitBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Saving...';
            submitBtn.disabled = true;
            
            // Simulate save process
            setTimeout(() => {
                submitBtn.innerHTML = originalText;
                submitBtn.disabled = false;
                alert('Profile information saved successfully!');
            }, 1500);
        });
    }
    
    // Settings form submission
    const settingsButtons = document.querySelectorAll('.settings-content button');
    settingsButtons.forEach(button => {
        button.addEventListener('click', function() {
            if (this.textContent.includes('Change Password') || this.textContent.includes('Two-Factor Authentication')) {
                // Add animation effect
                const originalText = this.innerHTML;
                this.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Processing...';
                this.disabled = true;
                
                // Simulate process
                setTimeout(() => {
                    this.innerHTML = originalText;
                    this.disabled = false;
                    alert('This feature would open a modal in a full implementation.');
                }, 1500);
            }
        });
    });
    
    // Add animation to cards on page load
    const cards = document.querySelectorAll('.card');
    cards.forEach((card, index) => {
        // Add delay for staggered animation
        setTimeout(() => {
            card.style.opacity = '0';
            card.style.transform = 'translateY(20px)';
            card.style.transition = 'opacity 0.5s ease, transform 0.5s ease';
            
            // Trigger animation
            setTimeout(() => {
                card.style.opacity = '1';
                card.style.transform = 'translateY(0)';
            }, 50);
        }, index * 100);
    });
    
    // Add hover effects to result cards
    const resultCards = document.querySelectorAll('.result-card');
    resultCards.forEach(card => {
        card.addEventListener('mouseenter', function() {
            this.style.transform = 'translateY(-10px)';
        });
        
        card.addEventListener('mouseleave', function() {
            this.style.transform = 'translateY(0)';
        });
    });
});

// Update history table to show reports online
function updateHistoryTable(history) {
    const tbody = document.querySelector('.history-table tbody');
    tbody.innerHTML = '';
    
    if (!history || history.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5">No history available</td></tr>';
        return;
    }
    
    history.forEach(item => {
        // Format date
        const date = new Date(item.timestamp);
        const formattedDate = date.toLocaleDateString() + ' ' + date.toLocaleTimeString();
        
        // Extract patient ID from prediction ID if not available
        const patientId = item.id ? `PAT-${item.id.substring(0, 8).toUpperCase()}` : 'Unknown';
        
        // Map diagnosis label and confidence
        let diagnosisLabel = 'Unknown';
        let confidence = 0;
        let statusClass = 'unknown';
        
        if (item.vgg_classifier && item.vgg_classifier.label) {
            diagnosisLabel = item.vgg_classifier.label;
            confidence = Math.round((item.vgg_classifier.prob || 0) * 100);
            
            // Map diagnosis to status class
            if (diagnosisLabel === 'Normal') {
                statusClass = 'no-stroke';
            } else if (diagnosisLabel === 'Hemorrhagic Stroke') {
                statusClass = 'stroke';
            } else if (diagnosisLabel === 'Ischemic Stroke') {
                statusClass = 'stroke';
            } else if (diagnosisLabel === 'Chronic Ischemic') {
                statusClass = 'stroke';
            } else if (diagnosisLabel === 'Other Abnormal Findings') {
                statusClass = 'unknown-findings';
            } else if (diagnosisLabel.includes('stroke')) {
                statusClass = 'stroke';
            }
        }
        
        // Map diagnosis label to display text
        let displayText = diagnosisLabel;
        if (diagnosisLabel === 'Normal') {
            displayText = 'Normal';
        } else if (diagnosisLabel === 'Hemorrhagic Stroke') {
            displayText = 'Hemorrhagic Stroke';
        } else if (diagnosisLabel === 'Ischemic Stroke') {
            displayText = 'Ischemic Stroke';
        } else if (diagnosisLabel === 'Chronic Ischemic') {
            displayText = 'Chronic Ischemic';
        } else if (diagnosisLabel === 'Other Abnormal Findings') {
            displayText = 'Other Abnormal Findings';
        } else if (diagnosisLabel.includes('stroke')) {
            displayText = 'Stroke Detected';
        } else {
            displayText = 'Unknown';
        }

        // Create table row
        const row = document.createElement('tr');
        row.innerHTML = `
            <td>${formattedDate}</td>
            <td>${patientId}</td>
            <td><span class="status ${statusClass}">${displayText}</span></td>
            <td>${confidence}%</td>
            <td>
                <button class="btn-small view-report" data-id="${item.id}">
                    <i class="fas fa-file-medical"></i> View Report
                </button>
            </td>
        `;
        
        tbody.appendChild(row);
    });
    
    // Add event listeners to view report buttons
    document.querySelectorAll('.view-report').forEach(button => {
        button.addEventListener('click', function() {
            const predictionId = this.getAttribute('data-id');
            viewReportForPrediction(predictionId);
        });
    });
}

// View report for a specific prediction from history
function viewReportForPrediction(predictionId) {
    // Show loading indicator
    const loadingOverlay = document.getElementById('loading-overlay');
    loadingOverlay.classList.remove('hidden');
    
    // Fetch and display HTML report in a modal
    fetch(`/export_html/${predictionId}`)
        .then(response => response.text())
        .then(htmlContent => {
            // Hide loading overlay
            loadingOverlay.classList.add('hidden');
            
            // Create modal to display report
            createReportModal(htmlContent);
        })
        .catch(error => {
            console.error('Error fetching report:', error);
            // Hide loading overlay
            loadingOverlay.classList.add('hidden');
            alert('Error loading report. Please try again.');
        });
}
