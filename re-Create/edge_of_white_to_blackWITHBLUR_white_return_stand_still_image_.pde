PImage composite; // Image where results are accumulated
PImage analyzing; // Image used for analyzing each frame
int imgIndex = 1;
float th = 100; // Threshold for determining if a pixel is white
float add = 0.01; // Fractional amount to add black values
float sub = 0.5; // Fractional amount to return to white effect
boolean processingDone = false;
int imgCount = 86;
//int imgCount = 1600;
//int imgCount = 260;
float gradientRadius = 12; // Variable radius for gradient effect

void setup() {
      size (1080, 1920);
//    size(720, 480); // Adjust size as needed
//  size(2592, 1944); // Adjust size as needed
  composite = createImage(width, height, RGB);
  analyzing = createImage(width, height, RGB);
  composite.loadPixels();
  // Initialize composite to all white
  for (int i = 0; i < composite.pixels.length; i++) {
    composite.pixels[i] = color(255);
  }
  composite.updatePixels();
  frameRate(1); // Process one image per second (adjust as needed)
}

void draw() {
  if (imgIndex < imgCount) {
    // Load and process the next image
  //  PImage img = loadImage("Yes" + imgIndex + ".jpg");
    PImage img = loadImage("mask_" + nf(imgIndex, 3) + ".jpg");
    img.loadPixels();
    
    // Apply 1-pixel blur
    img.filter(BLUR, 1);
    
    analyzing.copy(img, 0, 0, img.width, img.height, 0, 0, img.width, img.height);
    analyzing.loadPixels();
    
    for (int x = 0; x < img.width; x++) {
      for (int y = 0; y < img.height; y++) {
        color c = analyzing.get(x, y);
        float brightnessValue = brightness(c);
        
        if (brightnessValue > th) {
          // If pixel is white, check its neighbors
          boolean hasNonWhiteNeighbor = hasNonWhiteNeighbor(analyzing, x, y);
          if (hasNonWhiteNeighbor) {
            // Apply gradient effect around the detected edge
            applyGradientEffect(composite, x, y, add, gradientRadius);
          } else {
            // If white pixel is surrounded by white pixels, gradually return to white
            color original = composite.get(x, y);
            color newColor = lerpColor(original, color(255), sub);
            composite.set(x, y, newColor);
          }
        }
      }
    }
    composite.updatePixels();
    
    // Save composite after processing the image
    saveComposite();
    
    // Move to the next image and free up memory
    imgIndex++;
    println("Processing image " + imgIndex + " of " + imgCount);
    
    if (imgIndex >= imgCount) {
      processingDone = true;
      noLoop(); // Stop draw loop when done
      exit(); // Exit the program
    }
  }
}

// Check if a pixel has at least one non-white neighbor
boolean hasNonWhiteNeighbor(PImage img, int x, int y) {
  for (int dx = -1; dx <= 1; dx++) {
    for (int dy = -1; dy <= 1; dy++) {
      if (dx == 0 && dy == 0) continue; // Skip the current pixel
      
      int nx = x + dx;
      int ny = y + dy;
      
      if (nx >= 0 && nx < img.width && ny >= 0 && ny < img.height) {
        color neighborColor = img.get(nx, ny);
        if (brightness(neighborColor) <= th) {
          return true; // At least one non-white neighbor found
        }
      }
    }
  }
  return false; // No non-white neighbors
}

// Apply gradient effect to a variable-radius area around the detected edge
void applyGradientEffect(PImage img, int centerX, int centerY, float effectAmount, float radius) {
  for (int dx = -int(radius); dx <= int(radius); dx++) {
    for (int dy = -int(radius); dy <= int(radius); dy++) {
      int nx = centerX + dx;
      int ny = centerY + dy;
      
      if (nx >= 0 && nx < img.width && ny >= 0 && ny < img.height) {
        float distance = dist(centerX, centerY, nx, ny);
        float intensity = max(0, 1 - distance / radius); // Gradient effect: 1 at center, 0 at radius
        
        if (intensity > 0) {
          color original = img.get(nx, ny);
          color newColor = lerpColor(original, color(0), effectAmount * intensity);
          img.set(nx, ny, newColor);
        }
      }
    }
  }
}

void saveComposite() {
  String filename = "composite_th" + th + "_add" + add + "_sub" + sub + "_rad" + gradientRadius + ".jpg";
  composite.save(filename);
}
