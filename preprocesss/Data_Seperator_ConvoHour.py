from dateutil import parser  # Import the dateutil parser
from datetime import timedelta
import json
import random

DATA_FOLDER = './data/'
TIME_GAP_HOURS = 3  # Define the time gap threshold
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1
END_OF_LINE_TOKEN = "<EOL>"

# Load dataset
with open(f'{DATA_FOLDER}cleaned_chat_history.json', 'r', encoding='utf-8') as f:
    unsorted = json.load(f)

message_data = unsorted[0]['messages']

# Split messages into conversations based on time gap
conversations = []
current_conversation = []
last_timestamp = None

for message in message_data:
    timestamp = parser.isoparse(message['timestamp'])
    
    if last_timestamp is None or (timestamp - last_timestamp) > timedelta(hours=TIME_GAP_HOURS):
        # Start a new conversation
        if current_conversation:
            # Add EOL token at the end of the conversation
            current_conversation.append({"sender": None, "timestamp": None, "text": END_OF_LINE_TOKEN})
            conversations.append(current_conversation)
        current_conversation = []
    
    current_conversation.append(message)
    last_timestamp = timestamp

# Add the final conversation
if current_conversation:
    current_conversation.append({"sender": None, "timestamp": None, "text": END_OF_LINE_TOKEN})
    conversations.append(current_conversation)

# Shuffle conversations for random distribution
random.seed(42)  # Set seed for reproducibility
random.shuffle(conversations)

# Split into train, validation, and test sets
total_conversations = len(conversations)
train_end = int(total_conversations * TRAIN_SPLIT)
val_end = train_end + int(total_conversations * VAL_SPLIT)

train_conversations = conversations[:train_end]
val_conversations = conversations[train_end:val_end]
test_conversations = conversations[val_end:]

# Save the splits
def save_split(data, name):
    with open(f"{DATA_FOLDER}{name}.json", 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

save_split(train_conversations, "train")
save_split(test_conversations, "test")
save_split(val_conversations, "val")

print(f"Conversations split into:")
print(f"Train: {len(train_conversations)}, Validation: {len(val_conversations)}, Test: {len(test_conversations)}")
