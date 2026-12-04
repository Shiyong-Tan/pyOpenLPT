#ifndef BUBBLEREFIMG_H
#define BUBBLEREFIMG_H

#include <atomic>
#include <cstdint>
#include <string>
#include <typeinfo>
#include <vector>
#include <memory>

#include "BubbleResize.h"
#include "Matrix.h"
#include "ObjectInfo.h"
#include "STBCommons.h"
#include "myMATH.h"

class BubbleRefImg {
public:
  // user needs to make sure cam_list.useid_list is well defined
  BubbleRefImg() = default;
  BubbleRefImg(const BubbleRefImg &other);
  BubbleRefImg &operator=(const BubbleRefImg &other);

  ~BubbleRefImg() {};

  bool calBubbleRefImg(
      const std::vector<std::unique_ptr<Object3D>> &objs_out,
      const std::vector<std::vector<std::unique_ptr<Object2D>>> &bb2d_list_all,
      const std::vector<std::shared_ptr<::Camera>> &camera_models,
      const std::vector<Image> &img_input, std::string output_folder = "",
      double r_thres = 6, int n_bb_thres = 5);

  // Save reference images to folder (e.g. "BubbleRefImg_0.tif", etc.)
  bool saveRefImg(std::string folder, int n_cam) const;

  // Load reference images from folder and RECALCULATE intensity
  bool loadRefImg(std::string folder, int n_cam);

  const Image &operator[](int camID) const { return (*_images)[camID]; }
  std::uint64_t revision() const { return _revision; }
  bool hasMutableView() const { return _has_mutable_view; }

  std::shared_ptr<Image> mutableImageView(int camID) {
    auto &image = _images->at(camID);
    _has_mutable_view = true;
    return std::shared_ptr<Image>(_images, &image);
  }

  double getIntRef(int camID) const { return _intRef_list[camID]; };

  bool _is_valid = false;

private:
  // Writable views own the previous images across a reload or assignment.
  std::shared_ptr<std::vector<Image>> _images = std::make_shared<std::vector<Image>>();
  inline static std::atomic<std::uint64_t> _next_revision{1};
  std::uint64_t _revision = 0;
  bool _has_mutable_view = false;
  void beginUpdate();
  std::vector<double>
      _intRef_list; // average intensity of reference images for each camera
};

#endif // BUBBLEREFIMG_H
