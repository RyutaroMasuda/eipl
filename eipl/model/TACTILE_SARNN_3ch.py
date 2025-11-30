#
# Copyright (c) Since 2023 Ogata Laboratory, Waseda University
# Released under the MIT License.
#

import torch
import torch.nn as nn
from eipl.layer import SpatialSoftmax, InverseSpatialSoftmax


class TACTILESARNN3ch(nn.Module):
    #:: TACTILESARNN3ch
    """SARNN: Spatial Attention with Recurrent Neural Network.
    This model "explicitly" extracts positions from the image that are important to the task, such as the work object or arm position,
    and learns the time-series relationship between these positions and the robot's joint angles.
    The robot is able to generate robust motions in response to changes in object position and lighting.
    This model adds tactile image to SARNN.


    Arguments:
        rec_dim (int): The dimension of the recurrent state in the LSTM cell.
        k_dim (int, optional): The dimension of the attention points.
        joint_dim (int, optional): The dimension of the joint angles.
        temperature (float, optional): The temperature parameter for the softmax function.
        heatmap_size (float, optional): The size of the heatmap in the InverseSpatialSoftmax layer.
        kernel_size (int, optional): The size of the convolutional kernel.
        activation (str, optional): The name of activation function.
        im_size (list, optional): The size of the input image [height, width].
    """

    def __init__(
        self,
        rec_dim,
        k_dim=5,
        k_dim_tactile=5,
        joint_dim=14,
        temperature=1e-4,
        temperature_tactile=1e-4,
        heatmap_size=0.1,
        heatmap_size_tactile=0.1,
        kernel_size=3,
        im_size=[64, 64],
    ):
        super(TACTILESARNN3ch, self).__init__()

        self.k_dim = k_dim
        self.k_dim_tactile =k_dim_tactile
        activation = nn.LeakyReLU(negative_slope=0.3)

        sub_im_size = [
            im_size[0] - 3 * (kernel_size -1),
            im_size[1] - 3 * (kernel_size -1),
        ]

        self.temperature = temperature
        self.heatmap_size = heatmap_size
        self.temperature_tactile = temperature_tactile
        self.heatmap_size_tactile = heatmap_size_tactile

        # Positional Encoder(right eye)
        self.pos_encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 0),  # Convolutional layer 1
            activation,
            nn.Conv2d(16, 32, 3, 1, 0),  # Convolutional layer 2
            activation,
            nn.Conv2d(32, self.k_dim, 3, 1, 0),  # Convolutional layer 3
            activation,
            SpatialSoftmax(
                width=sub_im_size[1], 
                height=sub_im_size[0], 
                temperature=self.temperature,
                normalized=True,
            ), # Spatial Softmax layer
        )
        # Image Encoder（同じく同じ構造で再利用）
        self.im_encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 0),  # Convolutional layer 1
            activation,
            nn.Conv2d(16, 32, 3, 1, 0),  # Convolutional layer 2
            activation,
            nn.Conv2d(32, self.k_dim, 3, 1, 0),  # Convolutional layer 3
            activation, 
        )

        # Positional Encoder(tactile)
        self.pos_encoder_tactile = nn.Sequential(
            nn.Conv2d(3,16,3,1,0),
            activation,
            nn.Conv2d(16,32,3,1,0),
            activation,
            nn.Conv2d(32,self.k_dim_tactile,3,1,0),
            activation,
            SpatialSoftmax(
                width=sub_im_size[1],
                height=sub_im_size[0],
                temperature=self.temperature_tactile,
                normalized=True,
            ),
        )
        # Image Encoder(Tactile)
        self.im_encoder_tactile = nn.Sequential(
            nn.Conv2d(3,16,3,1,0),
            activation,
            nn.Conv2d(16,32,3,1,0),
            activation,
            nn.Conv2d(32,self.k_dim_tactile,3,1,0),
            activation,
        )

        # There are 2 k_dim for each images, that is (x,y) coordinates.
        rec_in = joint_dim + self.k_dim * 2 + self.k_dim_tactile * 2 
        self.rec = nn.LSTMCell(rec_in, rec_dim)  # LSTM cell

        # Joint Decoder
        self.decoder_joint = nn.Sequential(
            nn.Linear(rec_dim, joint_dim), activation
        )  

        # Point Decoder
        self.decoder_point = nn.Sequential(
            nn.Linear(rec_dim, self.k_dim * 2), activation
        )  

        # Tactile Point Decoder
        self.decoder_point_tactile = nn.Sequential(
            nn.Linear(rec_dim, self.k_dim_tactile *2), activation
        )

        # Inverse Spatial Softmax
        self.issm = InverseSpatialSoftmax(
            width=sub_im_size[1],
            height=sub_im_size[0],
            heatmap_size=self.heatmap_size,
            normalized=True,
        )

        # Image Decoder
        self.decoder_image = nn.Sequential(
            nn.ConvTranspose2d(
                self.k_dim, 32, 3, 1, 0
            ),  # Transposed Convolutional layer 1
            activation,
            nn.ConvTranspose2d(32, 16, 3, 1, 0),  # Transposed Convolutional layer 2
            activation,
            nn.ConvTranspose2d(16, 3, 3, 1, 0),  # Transposed Convolutional layer 3
            activation,
        )

        # Inverse Spatial Softmax for tactile
        self.issm_tactile = InverseSpatialSoftmax(
            width=sub_im_size[1],
            height=sub_im_size[0],
            heatmap_size=self.heatmap_size_tactile,
            normalized=True, 
        )

        # Image Decoder for tactile
        self.decoder_image_tactile = nn.Sequential(
            nn.ConvTranspose2d(
                self.k_dim_tactile, 32, 3, 1, 0
            ),  # Transposed Convolutional layer 1
            activation,
            nn.ConvTranspose2d(32, 16, 3, 1, 0),  # Transposed Convolutional layer 2
            activation,
            nn.ConvTranspose2d(16, 3, 3, 1, 0),  # Transposed Convolutional layer 3
            activation,
        )
        self.apply(self._weights_init)

    def _weights_init(self, m):
        """
        Tensorflow/Keras-like initialization
        """
        if isinstance(m, nn.LSTMCell):
            nn.init.xavier_uniform_(m.weight_ih)
            nn.init.orthogonal_(m.weight_hh)
            nn.init.zeros_(m.bias_ih)
            nn.init.zeros_(m.bias_hh)

        if (
            isinstance(m, nn.Conv2d)
            or isinstance(m, nn.ConvTranspose2d)
            or isinstance(m, nn.Linear)
        ):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, xi, xv, xt, state=None):
        """
        Forward pass of the TACTILE_SARNN module.
        Predicts the image, tactile image, joint angle, and attentions at the next time based on the image, tactile image, joint angle at time t.
        Predict the image, tactile image, joint angles, and attention points for the next state (t+1) based on
        the image, tactile image, joint angles of the current state (t).
        By inputting the predicted joint angles as control commands for the robot,
        it is possible to generate sequential motion based on sensor information.

        Arguments:
            xi (torch.Tensor): Input image tensor of shape (batch_size, channels, height, width).
            xv (torch.Tensor): Input vector tensor of shape (batch_size, input_dim).
            xt (torch.Tensor): Input tactile image tensor of shape(batch_size, channels, height, width)
            state (tuple, optional): Initial hidden state and cell state of the LSTM cell.

        Returns:
            y_image (torch.Tensor): Decoded image tensor of shape (batch_size, channels, height, width).
            y_joint (torch.Tensor): Decoded joint prediction tensor of shape (batch_size, joint_dim).
            enc_pts (torch.Tensor): Encoded points tensor of shape (batch_size, k_dim * 2).
            dec_pts (torch.Tensor): Decoded points tensor of shape (batch_size, k_dim * 2).
            rnn_hid (tuple): Tuple containing the hidden state and cell state of the LSTM cell.
            y_image_tactile (torch.Tensor): Reconstructed tactile image for t+1 with shape (B,C,H,W)
            enc_tactile_pts (torch.Tensor): Tactile attention points extracted from xt with shape(batch_size, k_dim_tactile * 2)
            dec_tactile_pts (torch.Tensor): Tactile atention points predicted for t+1 with shape(batch_size, k_dim_tactile * 2)
        """

        # Encode input image
        im_hid = self.im_encoder(xi)
        enc_pts, _ = self.pos_encoder(xi)
        im_tactile_hid = self.im_encoder_tactile(xt)
        enc_tactile_pts, _ = self.pos_encoder_tactile(xt)

        # Reshape encoded points and concatenate with input vector
        enc_pts = enc_pts.reshape(-1, self.k_dim * 2)
        enc_tactile_pts = enc_tactile_pts.reshape(-1, self.k_dim_tactile *2)
        hid = torch.cat([enc_pts, xv, enc_tactile_pts], -1)


        rnn_hid = self.rec(hid, state)  # LSTM forward pass
        y_joint = self.decoder_joint(rnn_hid[0])  # Decode joint prediction
        dec_pts = self.decoder_point(rnn_hid[0])  # Decode points
        dec_tactile_pts = self.decoder_point_tactile(rnn_hid[0])

        # Reshape decoded points
        dec_pts_in = dec_pts.reshape(-1, self.k_dim, 2)
        dec_tactile_pts_in = dec_tactile_pts.reshape(-1, self.k_dim_tactile,2)
        heatmap = self.issm(dec_pts_in)  # Inverse Spatial Softmax
        heatmap_tactile = self.issm_tactile(dec_tactile_pts_in)
        hid1 = torch.mul(heatmap, im_hid)  # Multiply heatmap with image feature `im_hid`
        hid2 = torch.mul(heatmap_tactile, im_tactile_hid)

        y_image = self.decoder_image(hid1)  # Decode image
        y_image_tactile = self.decoder_image_tactile(hid2)

        return y_image, y_joint, enc_pts, dec_pts, rnn_hid, y_image_tactile, enc_tactile_pts, dec_tactile_pts
