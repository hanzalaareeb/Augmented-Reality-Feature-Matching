#pragma once
#include "native_tracker.hpp"

// CPU rendering of the beveled head from avatar_preview.py on the virtual 18 cm print.
class CharacterOverlay {
    Matx33d camera;
    SolvePnPMethod poseMethod;
    vector<Point3f> plane;
    vector<Point3f> mesh;
    using Face = vector<int>;
    vector<Face> sides;
    Face front;

public:
    explicit CharacterOverlay(Size size, Matx33d projection = {640,0,280, 0,640,168, 0,0,1},
                              SolvePnPMethod method = SOLVEPNP_IPPE) : camera(projection), poseMethod(method) {
        const float x = .09f, y = x * (size.height - 1) / (size.width - 1);
        plane = {{-x,-y,0},{x,-y,0},{x,y,0},{-x,y,0}};
        const vector<Point2f> outline{{-.032f,-.029f},{.032f,-.029f},{.040f,-.021f},{.040f,.018f},
                                      {.030f,.027f},{-.030f,.027f},{-.040f,.018f},{-.040f,-.021f}};
        for (float z : {-.006f, -.025f})
            for (auto p : outline) mesh.emplace_back(p.x, p.y, z);
        for (int i = 0; i < 8; ++i) {
            int j = (i+1) % 8;
            sides.push_back({i,j,8+j,8+i});
            front.push_back(8+i);
        }
        for (float eye : {-.018f,.018f}) {
            for (auto p : vector<Point2f>{{-.005f,-.010f},{.005f,-.010f},{.005f,-.005f},{-.005f,-.005f}})
                mesh.emplace_back(eye+p.x, p.y, -.025f);
        }
        for (float mx : {-.012f,.012f,.012f,-.012f}) mesh.emplace_back(mx,.010f,-.025f);
    }

    bool draw(Mat& frame, const vector<Point2f>& estimated, double mouth) {
        Vec3d rotation, translation;
        if (!isContourConvex(estimated) || contourArea(estimated) < 16 ||
            !solvePnP(plane, estimated, camera, noArray(), rotation, translation, false, poseMethod) ||
            translation[2] <= .03) return false;
        float opening = float(.001 + .006 * mouth);
        for (int i = 0; i < 4; ++i) mesh[24+i].y = .010f + (i < 2 ? -opening : opening);
        vector<Point2f> pixels;
        projectPoints(mesh, rotation, translation, camera, noArray(), pixels);
        for (auto p : pixels)
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || std::abs(p.x)>1e5 || std::abs(p.y)>1e5) return false;
        auto polygon = [&](const Face& ids) {
            vector<Point> result;
            for (int i : ids) result.emplace_back(cvRound(pixels[i].x), cvRound(pixels[i].y));
            return result;
        };
        for (const auto& face : sides) fillConvexPoly(frame, polygon(face), Scalar(88,74,51), LINE_AA);
        auto face = polygon(front);
        fillConvexPoly(frame, face, Scalar(59,48,36), LINE_AA);
        polylines(frame, face, true, Scalar(209,215,166), 2, LINE_AA);
        for (int i : {16,20,24})
            fillConvexPoly(frame, polygon({i,i+1,i+2,i+3}), i==24 ? Scalar(132,184,251) : Scalar(173,237,161), LINE_AA);
        return true;
    }
};
