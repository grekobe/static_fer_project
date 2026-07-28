import cv2
import matplotlib.pyplot as plt


def main():
    frame = cv2.imread("data/happy_boy.jpg")
    print(frame.shape)
    plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    plt.show()

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    print(gray.shape)

if __name__ == "__main__":
    main()