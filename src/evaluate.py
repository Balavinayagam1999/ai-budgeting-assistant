from sklearn.metrics import classification_report, confusion_matrix

def evaluate_model(y_true, y_pred):
    print(classification_report(y_true, y_pred))

def get_confusion_matrix(y_true, y_pred, labels):
    return confusion_matrix(y_true, y_pred, labels=labels)