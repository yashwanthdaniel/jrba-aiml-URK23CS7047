
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch
from pathlib import Path

OUTPUT = Path(__file__).parent / "Task05_Sample_Predictions_Report.pdf"

doc = SimpleDocTemplate(
    str(OUTPUT),
    pagesize=A4,
    rightMargin=45,
    leftMargin=45,
    topMargin=45,
    bottomMargin=45
)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="MainTitle",
    parent=styles["Title"],
    alignment=TA_CENTER,
    textColor=colors.HexColor("#174A75"),
    fontSize=19,
    leading=25
))

story = []

def heading(text):
    story.append(Paragraph(text, styles["Heading2"]))
    story.append(Spacer(1, 8))

def para(text):
    story.append(Paragraph(text, styles["BodyText"]))
    story.append(Spacer(1, 8))

story.append(Paragraph(
    "SAMPLE PREDICTIONS REPORT",
    styles["MainTitle"]
))
story.append(Spacer(1, 12))

para("<b>Project:</b> AI/ML-Based Customer Churn Prediction "
     "and WhatsApp Complaint Classification System")
para("<b>Company:</b> Malligai Fibernet (MFN)")
para("<b>Role:</b> Trainee AI/ML Developer")

heading("1. Introduction")
para(
    "This report describes the sample prediction stage of the "
    "Malligai Fibernet machine learning project. The objective "
    "is to identify customers who may disconnect their broadband "
    "service and to classify customer complaints."
)

heading("2. Customer Churn Prediction")
para(
    "The churn prediction model uses customer information and "
    "patterns learned during training to estimate whether a "
    "customer is likely to leave the service. Predictions should "
    "be generated using the trained model and actual customer data."
)

heading("3. WhatsApp Complaint Classification")
para(
    "The complaint classification component is designed to "
    "categorise English and Tanglish messages. Examples include "
    "'net varala' and 'bill romba adhigam'. The actual predicted "
    "categories must be obtained by running the trained classifier."
)

heading("4. Sample Prediction Results")

data = [
    ["Input", "Prediction", "Status"],
    ["Customer churn", "Pending model execution", "Not verified"],
    ["net varala", "Pending classifier execution", "Not verified"],
    ["bill romba adhigam", "Pending classifier execution", "Not verified"]
]

table = Table(data, colWidths=[2*inch, 2.5*inch, 1.3*inch])
table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#174A75")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 8),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
]))
story.append(table)

heading("5. Interpretation")
para(
    "Churn predictions can help the company prioritise retention "
    "calls. Complaint classification can reduce manual ticket "
    "sorting. Model predictions must be validated before "
    "operational use."
)

heading("6. Limitations")
para(
    "This is a report template. Actual prediction outputs, "
    "customer examples, confidence scores, and complaint labels "
    "have not yet been verified against the project dataset."
)

heading("7. Conclusion")
para(
    "The prediction stage supports the goal of improving customer "
    "retention and automating complaint handling at Malligai "
    "Fibernet. The final report should be updated with actual "
    "execution results."
)

doc.build(story)
print(f"Report saved successfully: {OUTPUT}")
