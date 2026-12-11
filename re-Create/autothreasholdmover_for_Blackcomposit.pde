PImage[] images;      // Array to hold all loaded images
PImage compositeImg;  // Image to store the composite result

int offsetX = 0;      // X coordinate for placing images in the composite image

// Adjustable parameters
int numImages = 250;      // Number of images to load
String imagePrefix = "0";  // Prefix for image filenames
String imageExtension = ".png";  // File extension for images
int canvasWidth = 1920 + 200;   // Canvas width
int canvasHeight = 1080;   // Canvas height
float blurRadius = 10.0;   // Radius for the blur effect
float edgeBlendStrength = 0.3;  // Strength for blending edge pixels
float nonEdgeBlendStrength = 0.9;  // Strength for blending non-edge pixels
int backgroundColor = color(255); // Initial background color for the composite image (white)

void setup() {
  size(1920, 1080);  // Set canvas size
  images = new PImage[numImages];  // Initialize array for images

  println("Loading images...");
  // Load all images
  for (int i = 0; i < images.length; i++) {
    String filename = imagePrefix + nf(i, 3) + imageExtension;  // Construct filename
    images[i] = loadImage(filename);
    if (images[i] == null) {
      println("Failed to load image: " + filename);
    } else {
      println("Loaded image: " + filename);
      println("Image dimensions: " + images[i].width + " x " + images[i].height);
    }
  }

  // Iterate over different edge thresholds
  for (int edgeThreshold = 0; edgeThreshold <= 200; edgeThreshold += 10) {
    processAndSaveCompositeImage(edgeThreshold);
  }

  println("Processing completed for all thresholds.");
  noLoop();  // Stop draw loop since we are not using it
}

void processAndSaveCompositeImage(int edgeThreshold) {
  // Create a white composite image
  compositeImg = createImage(canvasWidth, canvasHeight, ARGB);
  compositeImg.loadPixels();
  for (int i = 0; i < compositeImg.pixels.length; i++) {
    compositeImg.pixels[i] = backgroundColor;  // Initialize with white
  }
  compositeImg.updatePixels();

  println("Processing images with edge threshold: " + edgeThreshold);
  // Process images and composite them horizontally
  offsetX = 0;
  for (PImage img : images) {
    if (img != null) {
      overlayEdgeWhitePixels(img, compositeImg, offsetX, 0, blurRadius, edgeThreshold);
      offsetX += 1;  // Shift the X coordinate for the next image by 1 pixel
    }
  }

  // Display the composite image
  image(compositeImg, 0, 0);

  // Save the composite image
  String filename = "composite_edge_threshold_" + edgeThreshold + ".jpg";
  println("Saving composite image: " + filename);
  compositeImg.save(filename);
  println("Composite image saved as '" + filename + "'");
}

void overlayEdgeWhitePixels(PImage src, PImage dst, int x, int y, float blurRadius, int edgeThreshold) {
  println("Applying blur with radius: " + blurRadius);
  // Apply a simple blur to the source image before processing
  PImage blurredSrc = src.get();
  blurredSrc.filter(BLUR, blurRadius);

  // Process the blurred image
  blurredSrc.loadPixels();
  dst.loadPixels();
  for (int sy = 0; sy < blurredSrc.height; sy++) {
    for (int sx = 0; sx < blurredSrc.width; sx++) {
      int srcIndex = sx + sy * blurredSrc.width;
      int dstIndex = (x + sx) + (y + sy) * dst.width;

      // Check bounds
      if (dstIndex >= 0 && dstIndex < dst.pixels.length && srcIndex < blurredSrc.pixels.length) {
        int srcPixel = blurredSrc.pixels[srcIndex];

        // Check if the source pixel is black
        if (brightness(srcPixel) <= edgeThreshold) {
          if (isEdgePixel(blurredSrc, sx, sy, edgeThreshold)) {
            // Smoothly blend towards white for edge black pixels
            int currentColor = dst.pixels[dstIndex];
            int newColor = lerpColor(currentColor, color(255), edgeBlendStrength); // Smoothly blend towards white
            dst.pixels[dstIndex] = newColor;
          } else {
            // Darken the composite image for non-edge black pixels
            int currentColor = dst.pixels[dstIndex];
            int newColor = lerpColor(currentColor, color(0), nonEdgeBlendStrength); // Smoothly blend towards black
            dst.pixels[dstIndex] = newColor;
          }
        }
      }
    }
  }
  dst.updatePixels();  // Update the pixels of the composite image
}

boolean isEdgePixel(PImage img, int x, int y, int threshold) {
  // Check if the pixel at (x, y) in img is black and neighbors white or lighter pixels

  // Check if current pixel is black
  int currentPixel = img.pixels[x + y * img.width];
  if (brightness(currentPixel) <= threshold) {  // Adjust threshold as needed
    // Check neighbors (8-connected)
    int[] dx = {-1, 0, 1, -1, 1, -1, 0, 1};
    int[] dy = {-1, -1, -1, 0, 0, 1, 1, 1};

    for (int i = 0; i < 8; i++) {
      int nx = x + dx[i];
      int ny = y + dy[i];

      // Check bounds
      if (nx >= 0 && nx < img.width && ny >= 0 && ny < img.height) {
        int neighborPixel = img.pixels[nx + ny * img.width];
        if (brightness(neighborPixel) > threshold) {  // Neighbor is not black
          return true;  // Pixel is black and on the edge
        }
      }
    }
  }

  return false;  // Pixel is not black or not on the edge
}
