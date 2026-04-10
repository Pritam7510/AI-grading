from tkinter import Tk, filedialog, Button, Label, Listbox, Scrollbar, messagebox, Frame, Text, Canvas, BOTH, LEFT, RIGHT, END
from tkinter import ttk
import logging
import os
from dotenv import load_dotenv
from PIL import Image, ImageTk
import threading

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    from ocr.easyocr_extraction import extract_text_from_image
    from models.inference import predict_answer_score
    from evaluation.performance_metrics import generate_performance_report
    logger.info("All modules imported successfully")
except ImportError as e:
    logger.error(f"Error importing modules: {e}")
    messagebox.showerror("Import Error", f"Failed to import required modules: {e}")
    raise

def process_images():
    """Uploads images, extracts text, and evaluates answers - runs in separate thread."""
    # Show a message that processing started
    status_label.config(text="Status: Opening file dialog...", fg="blue")
    root.update()
    
    # Run processing in background thread
    def _process():
        try:
            logger.info("Opening file dialog...")
            image_paths = filedialog.askopenfilenames(
                title="Select Answer Images", 
                filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp")]
            )

            if not image_paths:
                logger.warning("No images selected")
                status_label.config(text="Status: No images selected", fg="orange")
                return

            all_scores = []
            y_true, y_pred = [], []
            processed_count = 0

            status_label.config(text=f"Status: Processing {len(image_paths)} images...", fg="blue")
            progress_bar['maximum'] = len(image_paths)
            progress_bar['value'] = 0
            root.update()

            # Clear previous results
            listbox.delete(0, "end")
            
            listbox.insert("end", "="*70)
            listbox.insert("end", "AUTOMATED ANSWER GRADING SYSTEM")
            listbox.insert("end", "="*70)
            listbox.insert("end", f"\nProcessing {len(image_paths)} images...\n")
            listbox.see("end")
            root.update()

            for idx, image_path in enumerate(image_paths):
                try:
                    logger.info(f"Processing image {idx+1}/{len(image_paths)}: {image_path}")
                    status_label.config(text=f"Processing: {os.path.basename(image_path)} ({idx+1}/{len(image_paths)})", fg="blue")
                    progress_bar['value'] = idx
                    root.update()
                    
                    text_list = extract_text_from_image(image_path)

                    if not text_list or not isinstance(text_list, list):
                        logger.warning(f"No text detected in {image_path}")
                        listbox.insert("end", f"\n[⚠ SKIP] No text detected in {os.path.basename(image_path)}")
                        root.update()
                        continue

                    text = " ".join(str(item) for item in text_list)
                    split_text = text.split("?")

                    if len(split_text) < 2:
                        logger.warning(f"Could not extract valid Q&A from {image_path}")
                        listbox.insert("end", f"\n[⚠ SKIP] Invalid format in {os.path.basename(image_path)}")
                        root.update()
                        continue
                    
                    question = split_text[0].strip() + "?"
                    user_answer = split_text[1].strip()

                    if not question or not user_answer:
                        logger.warning(f"Invalid text format in {image_path}")
                        listbox.insert("end", f"\n[⚠ SKIP] Empty question or answer in {os.path.basename(image_path)}")
                        root.update()
                        continue

                    score = predict_answer_score(question, user_answer)
                    all_scores.append(score)
                    processed_count += 1

                    # Threshold for classification
                    predicted_label = 1 if score > 5.0 else 0
                    y_true.append(1)
                    y_pred.append(predicted_label)

                    # Update UI with results
                    status_icon = "✓ CORRECT" if predicted_label == 1 else "✗ INCORRECT"
                    result_text = f"\n[{processed_count}] Image: {os.path.basename(image_path)}"
                    result_text += f"\n    Q: {question[:50]}..." if len(question) > 50 else f"\n    Q: {question}"
                    result_text += f"\n    A: {user_answer[:50]}..." if len(user_answer) > 50 else f"\n    A: {user_answer}"
                    result_text += f"\n    Score: {score:.2f}/10.0 - {status_icon}"
                    
                    listbox.insert("end", result_text)
                    root.after(0, listbox.see, "end")
                    root.update()
                    
                except Exception as e:
                    logger.error(f"Error processing image {image_path}: {e}", exc_info=True)
                    listbox.insert("end", f"\n[❌ ERROR] {os.path.basename(image_path)}: {str(e)}")
                    root.update()
                    continue

            progress_bar['value'] = len(image_paths)
            root.update()

            # Generate comprehensive report
            if y_true and y_pred and all_scores:
                logger.info(f"Processed {processed_count} images successfully. Generating performance report...")
                listbox.insert("end", "\n" + "="*70)
                listbox.insert("end", "GENERATING PERFORMANCE METRICS REPORT...")
                listbox.insert("end", "="*70 + "\n")
                root.update()
                
                # Generate report with scores
                report_data = generate_performance_report(y_true, y_pred, scores=all_scores)
                
                if report_data is not None:
                    listbox.insert("end", "\n" + "="*70)
                    listbox.insert("end", "PERFORMANCE METRICS SUMMARY")
                    listbox.insert("end", "="*70)
                    listbox.insert("end", f"\nTotal Images Processed: {processed_count}")
                    listbox.insert("end", f"Accuracy:  {report_data['accuracy']:.4f} ({report_data['accuracy']*100:.2f}%)")
                    listbox.insert("end", f"Precision: {report_data['precision']:.4f} ({report_data['precision']*100:.2f}%)")
                    listbox.insert("end", f"Recall:    {report_data['recall']:.4f} ({report_data['recall']*100:.2f}%)")
                    listbox.insert("end", f"F1-Score:  {report_data['f1']:.4f}")
                    listbox.insert("end", "\n" + "="*70)
                    listbox.insert("end", "✓ Report generated successfully! Check console for detailed charts.")
                    listbox.insert("end", "="*70)
                    root.update()
                    status_label.config(text=f"Status: ✓ COMPLETED! Processed {processed_count} images", fg="green")
                else:
                    listbox.insert("end", "\n⚠ Report generation completed with warnings")
                    status_label.config(text="Status: Completed with warnings", fg="orange")
                    root.update()
            else:
                logger.warning("No valid predictions to generate a report")
                status_label.config(text="Status: No valid predictions generated", fg="red")
                listbox.insert("end", "\n\n❌ Error: No valid predictions to generate report")
                root.update()
                
        except Exception as e:
            logger.error(f"Unexpected error in process_images: {e}", exc_info=True)
            status_label.config(text=f"Status: Error - {str(e)}", fg="red")
            messagebox.showerror("Processing Error", f"An error occurred:\n{e}")
    
    # Start processing in a background thread
    thread = threading.Thread(target=_process, daemon=True)
    thread.start()

# Create UI Window
root = Tk()
root.title("Automated Answer Grading System v2.0")
root.geometry("950x750")
root.resizable(True, True)

# Set window background color
root.configure(bg="#f0f0f0")

# Style Configuration
BG_COLOR = "#f0f0f0"
HEADER_COLOR = "#2c3e50"
BUTTON_COLOR = "#3498db"
SUCCESS_COLOR = "#27ae60"
ERROR_COLOR = "#e74c3c"

# ===== TOP FRAME (HEADER) =====
header_frame = Frame(root, bg=HEADER_COLOR, height=80)
header_frame.pack(fill="x", pady=0)

title_label = Label(header_frame, text="📚 Automated Answer Grading System", 
                   font=("Arial", 18, "bold"), bg=HEADER_COLOR, fg="white")
title_label.pack(pady=15)

subtitle_label = Label(header_frame, text="Upload answer images and get instant grading with detailed analytics", 
                      font=("Arial", 10), bg=HEADER_COLOR, fg="#ecf0f1")
subtitle_label.pack(pady=0)

# ===== STATUS FRAME =====
status_frame = Frame(root, bg=BG_COLOR)
status_frame.pack(fill="x", padx=10, pady=10)

status_label = Label(status_frame, text="Status: Ready to process images", 
                    font=("Arial", 11, "bold"), fg=SUCCESS_COLOR, bg=BG_COLOR)
status_label.pack(anchor="w")

# ===== PROGRESS BAR =====
progress_frame = Frame(root, bg=BG_COLOR)
progress_frame.pack(fill="x", padx=10, pady=5)

progress_label = Label(progress_frame, text="Progress:", font=("Arial", 9), bg=BG_COLOR)
progress_label.pack(anchor="w")

progress_bar = ttk.Progressbar(progress_frame, length=400, mode='determinate', 
                               style='TProgressbar')
progress_bar.pack(fill="x", pady=5)

# ===== BUTTONS FRAME =====
button_frame = Frame(root, bg=BG_COLOR)
button_frame.pack(pady=12)

upload_button = Button(button_frame, text="📤 Upload Images & Grade", 
                      command=process_images, font=("Arial", 12, "bold"), 
                      bg=BUTTON_COLOR, fg="white", padx=25, pady=12,
                      activebackground="#2980b9", cursor="hand2", relief="raised", bd=2)
upload_button.pack(side="left", padx=8)

clear_button = Button(button_frame, text="🗑️  Clear Results", 
                     font=("Arial", 11, "bold"), bg="#95a5a6", fg="white", 
                     padx=18, pady=10, activebackground="#7f8c8d", cursor="hand2", relief="raised", bd=2)
def clear_listbox():
    listbox.delete(0, "end")
    progress_bar['value'] = 0
    status_label.config(text="Status: Ready to process images", fg=SUCCESS_COLOR)

clear_button.config(command=clear_listbox)
clear_button.pack(side="left", padx=8)

# ===== RESULTS SECTION =====
results_label = Label(root, text="📊 Processing Results:", font=("Arial", 11, "bold"), 
                     bg=BG_COLOR, fg=HEADER_COLOR)
results_label.pack(anchor="w", padx=10, pady=(10, 5))

# ===== RESULT LISTBOX WITH SCROLLBAR =====
listbox_frame = Frame(root, bg="white", relief="solid", bd=1)
listbox_frame.pack(fill="both", expand=True, padx=10, pady=5)

listbox = Listbox(listbox_frame, font=("Courier", 9), height=20, 
                 bg="white", fg="#2c3e50", bd=0, highlightthickness=0)
listbox.pack(side="left", fill="both", expand=True)

scrollbar = Scrollbar(listbox_frame, command=listbox.yview)
scrollbar.pack(side="right", fill="y")
listbox.config(yscrollcommand=scrollbar.set)

# ===== FOOTER =====
footer_frame = Frame(root, bg=HEADER_COLOR, height=30)
footer_frame.pack(fill="x", side="bottom")

footer_label = Label(footer_frame, 
                    text="✓ Images uploaded and evaluated instantly | 📊 Real-time performance metrics | 🎯 Accuracy-based grading",
                    font=("Arial", 8), bg=HEADER_COLOR, fg="#ecf0f1")
footer_label.pack(pady=5)

logger.info("Enhanced UI initialized successfully")
root.mainloop()
