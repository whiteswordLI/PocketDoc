import pandas as pd
import json
import glob
import os
import sys
import random

"""
关于 chat_template.json 的解析说明：
该模板是 Jinja2 格式，用于将 messages 列表转换为模型输入的字符串。

1. 角色标记 (Role Markers):
   模板使用 <|im_start|>role 和 <|im_end|> 来包裹每一轮对话。
   例如：<|im_start|>user\n你好<|im_end|>\n

2. 内容处理 (Content Handling):
   模板中有逻辑判断：{%- if message.content is string %}
   - 如果 content 是字符串（本脚本生成的情况），直接输出文本。
   - 如果 content 是列表（else 分支），则会遍历列表查找 'image' 或 'video' 字段，并插入 <|vision_start|> 等特殊 token。
   
3. 系统提示词 (System Prompt):
   模板开头处理 system role。如果传入了 tools，它会自动追加工具调用的说明。
   本脚本手动构建了 system_content，对应模板中的 messages[0].role == 'system'。

4. 对应关系:
   Python Dict: {"role": "user", "content": "问题"}
   Template: <|im_start|>user\n问题<|im_end|>\n
"""

def main():
    target_dir = '/public/whitesword/minimindv2/data/originaldata/data'
    
    # Find all CSV files in the target directory recursively
    # Added '**' and recursive=True to search in subdirectories
    csv_files = glob.glob(os.path.join(target_dir, '**', '*.csv'), recursive=True)
    output_file = 'formatted_data.jsonl'
    test_file = 'test.jsonl'
    example_file = 'example.jsonl'
    
    print(f"Searching in: {target_dir}")
    print(f"Found {len(csv_files)} CSV files.")
    
    # Collect all records first to shuffle and split
    all_records = []

    for file_path in csv_files:
        try:
            print(file_path)
            # Read CSV file
            try:
                df = pd.read_csv(file_path, encoding='utf-8')
            except UnicodeDecodeError:
                # Fallback to gb18030 (superset of gbk) if utf-8 fails
                print(f"UTF-8 failed for {os.path.basename(file_path)}, trying GB18030...")
                df = pd.read_csv(file_path, encoding='gb18030')
            
            # Check for required columns
            required_columns = ['department', 'ask', 'answer', 'title']
            if not all(col in df.columns for col in required_columns):
                print(f"Skipping {file_path}: Missing required columns {required_columns}.")
                continue
            
            # Fill NaN values
            df = df.fillna('')

            for _, row in df.iterrows():
                # Construct System Prompt using department and title
                # This provides context to the model
                #system_content = f"Department: {row['department']}. Title: {row['title']}."
                
                # Construct messages list compatible with the VLA chat template
                # Note: Even though the template is for VLA (Vision-Language-Action),
                # we pass content as simple strings since there are no images/videos.
                # The template logic `{% if message.content is string %}` handles this case.
                messages = [
                    # {
                    #     "role": "system",
                    #     "content": system_content
                    # },
                    {
                        "role": "user",
                        "content": str(row['ask'])
                    },
                    {
                        "role": "assistant",
                        "content": str(row['answer'])
                    }
                ]
                
                # Create the record object
                # Changed key from 'messages' to 'conversations' to match SFTDataset
                record = {"conversations": messages}
                all_records.append(record)
                
            print(f"Processed {file_path}")
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    # Shuffle and split data
    random.shuffle(all_records)
    total_records = len(all_records)
    test_size = int(total_records * 0.15)
    
    test_data = all_records[:test_size]
    train_data = all_records[test_size:]
    
    # Extract examples (first 20 from shuffled records)
    example_data = all_records[:20]
    
    print(f"Total records: {total_records}")
    print(f"Train records (85%): {len(train_data)}")
    print(f"Test records (15%): {len(test_data)}")

    # Write train data
    with open(output_file, 'w', encoding='utf-8') as f_out:
        for record in train_data:
            f_out.write(json.dumps(record, ensure_ascii=False) + '\n')

    # Write test data
    with open(test_file, 'w', encoding='utf-8') as f_test:
        for record in test_data:
            f_test.write(json.dumps(record, ensure_ascii=False) + '\n')

    # Write example data
    with open(example_file, 'w', encoding='utf-8') as f_ex:
        for record in example_data:
            f_ex.write(json.dumps(record, ensure_ascii=False) + '\n')

    print(f"Transformation complete. Train data saved to {output_file}, Test data saved to {test_file}, Examples saved to {example_file}")

if __name__ == "__main__":
    main()
