PImage compositeImg;  // Image to store the composite result

int offsetX = 0;      // X coordinate for placing images in the composite image

// Adjustable parameters
int numImages = 290;      // Number of images to load
String imagePrefix = "shadow_1";  // Prefix for image filenames
String imageExtension = ".jpg";  // File extension for images
int canvasWidth = 2592 + 290;   // Canvas width
int canvasHeight = 1944;   // Canvas height
float blurRadius = 1.0;   // Radius for the blur effect
float edgeBlendStrength = 0.01;  // Strength for blending edge pixels
float nonEdgeBlendStrength = 0.02;  // Strength for blending non-edge pixels
int backgroundColor = color(255); // Initial background color for the composite image (white)

void setup() {
  size(1920, 1080);  // Set canvas size
  compositeImg = createImage(canvasWidth, canvasHeight, ARGB);
  compositeImg.loadPixels();
  for (int i = 0; i < compositeImg.pixels.length; i++) {
    compositeImg.pixels[i] = backgroundColor;  // Initialize with white
  }
  compositeImg.updatePixels();

  println("Processing images with edge threshold: 50");

  // Process images one by one
  for (int i = 0; i < numImages; i++) {
    String filename = imagePrefix + nf(i, 4) + imageExtension;  // Construct filename
    PImage img = loadImage(filename);
    if (img == null) {
      println("Failed to load image: " + filename);
      continue;
    }

    println("Loaded image: " + filename);
    println("Image dimensions: " + img.width + " x " + img.height);

    // Process the image and update the composite image
    overlayEdgeWhitePixels(img, compositeImg, offsetX, 0, blurRadius, 50);
    offsetX += 1;  // Shift the X coordinate for the next image by 1 pixel

    // Display the intermediate result
    image(compositeImg, 0, 0);
    delay(100);  // Adjust delay as needed for real-time display

    // Clear the loaded image from memory
    img = null;
    System.gc();  // Suggest to the JVM to perform garbage collection
  }

  // Save the final composite image
  String finalFilename = "composite_edge_threshold_50.jpg";
  println("Saving composite image: " + finalFilename);
  compositeImg.save(finalFilename);
  println("Composite image saved as '" + finalFilename + "'");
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
        float srcBrightness = brightness(srcPixel);

        if (srcBrightness <= edgeThreshold) {
          // Determine blending amount
          float blendAmount = (srcBrightness / edgeThreshold) * nonEdgeBlendStrength;
          // Ensure the amount does not reduce the pixel value below 0
          int currentColor = dst.pixels[dstIndex];
          int newColor = lerpColor(currentColor, color(0), blendAmount); // Smoothly blend towards black
          dst.pixels[dstIndex] = newColor;
        } else {
          // For non-black pixels (or edge pixels), build up the white values
          int currentColor = dst.pixels[dstIndex];
          int newColor = lerpColor(currentColor, color(255), edgeBlendStrength); // Smoothly blend towards white
          dst.pixels[dstIndex] = newColor;
        }
      }
    }
  }
  dst.updatePixels();  // Update the pixels of the composite image
}
