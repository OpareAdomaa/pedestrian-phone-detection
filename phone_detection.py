"""Pedestrian mobile phone detection using YOLO and OpenCV.

Detects people and mobile phones in a street image, links each phone to the
person who appears to be holding it, and shows/saves an annotated image with
the totals.

People are detected on the whole image. Phones are small, so they are
detected on overlapping full-resolution tiles (crops) of the image instead,
and duplicate phone boxes from overlapping tiles are merged afterwards.
"""

import argparse
import os
import sys

import cv2
import torch
from torchvision.ops import nms
from ultralytics import YOLO

# Class IDs in the COCO dataset that the pretrained YOLO model was trained on.
PERSON_CLASS = 0
PHONE_CLASS = 67

# Tiling settings for phone detection (in pixels of the original image).
TILE_SIZE = 1600
TILE_OVERLAP = 400      # so a phone on a tile border is fully inside at least one tile
TILE_INFERENCE_SIZE = 1024
MERGE_IOU = 0.5         # phone boxes overlapping more than this are treated as duplicates

# A phone is linked to a person only if at least this fraction of the
# phone box lies inside the person box.
MIN_PHONE_INSIDE = 0.5

# Box colours in OpenCV's BGR order.
COLOR_PHONE_USER = (0, 200, 0)     # green: person with a phone visible
COLOR_PERSON = (200, 130, 0)       # blue: other people
COLOR_PHONE = (0, 0, 255)          # red: phones

RESULTS_FOLDER = "results"
DISPLAY_WIDTH = 1600               # on-screen window width; the saved image stays full size


def parse_arguments():
    """Read the command-line options."""
    parser = argparse.ArgumentParser(
        description="Detect people and mobile phones in a street image."
    )
    parser.add_argument("--source", required=True, help="Path to the input image.")
    parser.add_argument("--model", default="yolo26m.pt", help="YOLO model weights.")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Minimum confidence for people (0-1).")
    parser.add_argument("--phone-conf", type=float, default=0.15,
                        help="Minimum confidence for phones (0-1).")
    parser.add_argument("--imgsz", type=int, default=1280,
                        help="Inference size for the whole-image person pass.")
    return parser.parse_args()


def tile_starts(length, tile, overlap):
    """Return the start positions of tiles covering a line of `length` pixels."""
    if length <= tile:
        return [0]
    step = tile - overlap
    starts = list(range(0, length - tile, step))
    starts.append(length - tile)  # last tile ends exactly at the image edge
    return starts


def detect_persons(model, image, conf, imgsz):
    """Detect people on the whole image. Returns a list of (x1, y1, x2, y2, conf)."""
    result = model.predict(image, conf=conf, imgsz=imgsz,
                           classes=[PERSON_CLASS], verbose=False)[0]
    persons = []
    for box in result.boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        persons.append((x1, y1, x2, y2, float(box.conf.item())))
    return persons


def detect_phones(model, image, conf):
    """Detect phones on overlapping tiles. Returns a list of (x1, y1, x2, y2, conf)."""
    height, width = image.shape[:2]
    boxes = []
    scores = []

    for top in tile_starts(height, TILE_SIZE, TILE_OVERLAP):
        for left in tile_starts(width, TILE_SIZE, TILE_OVERLAP):
            tile = image[top:top + TILE_SIZE, left:left + TILE_SIZE]
            result = model.predict(tile, conf=conf, imgsz=TILE_INFERENCE_SIZE,
                                   classes=[PHONE_CLASS], verbose=False)[0]
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                # Shift the box from tile coordinates back to full-image coordinates.
                boxes.append([x1 + left, y1 + top, x2 + left, y2 + top])
                scores.append(float(box.conf.item()))

    if not boxes:
        return []

    # The same phone can appear in two overlapping tiles: keep only the best box.
    keep = nms(torch.tensor(boxes), torch.tensor(scores), MERGE_IOU)
    phones = []
    for i in keep.tolist():
        x1, y1, x2, y2 = (int(v) for v in boxes[i])
        phones.append((x1, y1, x2, y2, scores[i]))
    return phones


def fraction_inside(phone, person):
    """Return the fraction of the phone box's area that lies inside the person box."""
    px1, py1, px2, py2 = phone[:4]
    qx1, qy1, qx2, qy2 = person[:4]
    overlap_w = max(0, min(px2, qx2) - max(px1, qx1))
    overlap_h = max(0, min(py2, qy2) - max(py1, qy1))
    phone_area = max(1, (px2 - px1) * (py2 - py1))
    return (overlap_w * overlap_h) / phone_area


def associate_phones(persons, phones):
    """Link each phone to at most one person.

    Rule: a person is a candidate if at least MIN_PHONE_INSIDE of the phone box
    lies inside their box. Among candidates, pick the one containing the most
    of the phone; on a tie, pick the person whose box centre is horizontally
    closest to the phone's centre.

    Returns a list with one entry per phone: the index of the person it was
    linked to, or None if the phone could not be linked to anyone.
    """
    assignment = []
    for phone in phones:
        phone_center_x = (phone[0] + phone[2]) / 2
        best_person = None
        best_key = None

        for index, person in enumerate(persons):
            inside = fraction_inside(phone, person)
            if inside < MIN_PHONE_INSIDE:
                continue
            person_center_x = (person[0] + person[2]) / 2
            # Higher overlap wins; smaller horizontal distance breaks ties.
            key = (inside, -abs(person_center_x - phone_center_x))
            if best_key is None or key > best_key:
                best_key = key
                best_person = index

        assignment.append(best_person)
    return assignment


def count_results(persons, phones, assignment):
    """Return the summary numbers as a dictionary."""
    # A person holding two phones is still only one phone user.
    phone_users = {index for index in assignment if index is not None}
    return {
        "people": len(persons),
        "phones": len(phones),
        "phone_users": len(phone_users),
        "unassigned_phones": assignment.count(None),
    }


def draw_label(image, text, x, y, color, font_scale, thickness):
    """Draw text on a filled background box with its bottom-left corner at (x, y)."""
    (text_w, text_h), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    y = max(y, text_h + baseline)  # keep the label inside the image
    cv2.rectangle(image, (x, y - text_h - baseline), (x + text_w, y), color, -1)
    cv2.putText(image, text, (x, y - baseline), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_results(image, persons, phones, assignment, counts):
    """Return a copy of the image with boxes, labels and a summary panel drawn on it."""
    output = image.copy()

    # Scale line widths and text to the image size so they are readable on
    # both small and very large images.
    scale = max(image.shape[1] / 1600, 0.5)
    box_thickness = max(1, int(2 * scale))
    font_scale = 0.6 * scale
    text_thickness = max(1, int(1.5 * scale))

    phone_users = {index for index in assignment if index is not None}

    # Draw phone users last so their labels end up on top and stay readable.
    draw_order = sorted(range(len(persons)), key=lambda index: index in phone_users)
    for index in draw_order:
        x1, y1, x2, y2, confidence = persons[index]
        if index in phone_users:
            color, text = COLOR_PHONE_USER, f"Person - phone visible {confidence:.2f}"
        else:
            color, text = COLOR_PERSON, f"Person {confidence:.2f}"
        cv2.rectangle(output, (x1, y1), (x2, y2), color, box_thickness)
        draw_label(output, text, x1, y1, color, font_scale, text_thickness)

    for x1, y1, x2, y2, confidence in phones:
        cv2.rectangle(output, (x1, y1), (x2, y2), COLOR_PHONE, box_thickness)
        draw_label(output, f"Phone {confidence:.2f}", x1, y2 + int(25 * scale),
                   COLOR_PHONE, font_scale, text_thickness)

    # Summary panel in the top-left corner.
    lines = [
        f"People detected: {counts['people']}",
        f"Phones detected: {counts['phones']}",
        f"Estimated visible phone users: {counts['phone_users']}",
    ]
    panel_scale = 1.2 * scale
    panel_thickness = max(1, int(2.5 * scale))
    line_height = int(45 * scale)
    margin = int(15 * scale)
    panel_w = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX,
                                  panel_scale, panel_thickness)[0][0] for line in lines)
    cv2.rectangle(output, (0, 0),
                  (panel_w + 2 * margin, line_height * len(lines) + 2 * margin),
                  (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(output, line, (margin, margin + line_height * (i + 1) - int(10 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, panel_scale, (255, 255, 255),
                    panel_thickness, cv2.LINE_AA)

    return output


def save_result(output, source_path):
    """Save the annotated image to the results folder and return its path."""
    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    name = os.path.splitext(os.path.basename(source_path))[0]
    path = os.path.join(RESULTS_FOLDER, f"{name}_result.jpg")
    cv2.imwrite(path, output)
    return path


def show_result(output):
    """Show the result in a window scaled to fit the screen, until a key is pressed."""
    window = "Pedestrian phone detection (press any key to close)"
    height, width = output.shape[:2]
    display_scale = min(1.0, DISPLAY_WIDTH / width)
    preview = cv2.resize(output, (int(width * display_scale), int(height * display_scale)))

    cv2.imshow(window, preview)
    # Close on any key press, or when the window is closed with the mouse.
    while cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1:
        if cv2.waitKey(100) != -1:
            break
    cv2.destroyAllWindows()


def main():
    args = parse_arguments()

    image = cv2.imread(args.source)
    if image is None:
        print(f"Error: could not read the image '{args.source}'. Check the file path.")
        sys.exit(1)

    model = YOLO(args.model)
    persons = detect_persons(model, image, args.conf, args.imgsz)
    phones = detect_phones(model, image, args.phone_conf)

    height, width = image.shape[:2]
    print(f"Image: {args.source} ({width}x{height})")
    print(f"Model: {args.model} | person imgsz: {args.imgsz} conf: {args.conf} "
          f"| phone tiles: {TILE_SIZE}px @ {TILE_INFERENCE_SIZE} conf: {args.phone_conf}")
    assignment = associate_phones(persons, phones)
    counts = count_results(persons, phones, assignment)

    for (x1, y1, x2, y2, confidence), person_index in zip(phones, assignment):
        if person_index is None:
            owner = "not linked to any person"
        else:
            px1, py1, px2, py2, _ = persons[person_index]
            owner = f"linked to person #{person_index} at ({px1}, {py1}, {px2}, {py2})"
        print(f"  phone at ({x1}, {y1}, {x2}, {y2}) conf {confidence:.2f} -> {owner}")

    print(f"People detected:               {counts['people']}")
    print(f"Phones detected:               {counts['phones']}")
    print(f"Estimated visible phone users: {counts['phone_users']}")
    print(f"Phones not linked to a person: {counts['unassigned_phones']}")

    output = draw_results(image, persons, phones, assignment, counts)
    saved_path = save_result(output, args.source)
    print(f"Annotated image saved to: {saved_path}")
    show_result(output)


if __name__ == "__main__":
    main()
