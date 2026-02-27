import os
def get_booklist():
    folder_path = "./bookspdfs"
    filenames = [
        os.path.splitext(file)[0]
        for file in os.listdir(folder_path)
        if os.path.isfile(os.path.join(folder_path, file))
        and file.lower().endswith(".pdf")
    ]
    return ", ".join(filenames)

if __name__ == "__main__":
    print(get_booklist())
